"""Audit folded attention and the OLMo 3 Q/K RMS adaptation on CPU."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import DynamicCache, Olmo3Config
from transformers.models.olmo3.modeling_olmo3 import Olmo3DecoderLayer, Olmo3RotaryEmbedding

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_sliding_rotary_config

SOURCE = Path("data/models/olmo-base")
CORPUS = Path("data/eval/wiki_train.jsonl")
WIDTH = 102
STEPS = 128
AUDIT_LAYERS = (0, 3)
TARGET = 6_849_500_672
HEADS = 32
DIM = 128
HIDDEN = HEADS * DIM


def parameter_budget(dense):
    delta = dense - TARGET
    # Removing one dimension per head and layer shrinks Q,K or V,O. Only Q,K have norm gains.
    unit = HEADS * (2 * HIDDEN)
    norm_unit = HEADS * 2
    step = (2 * unit + norm_unit) * 2
    drop_nearest = round(delta / step)
    matched = dense - drop_nearest * step
    options = []
    for qk_drop in range(0, 32 * (DIM - 2) + 1, 2):
        remaining = delta - (unit + norm_unit) * qk_drop
        v_drop, residue = divmod(remaining, unit)
        if not residue and 0 <= v_drop <= 32 * (DIM - 1):
            options.append((qk_drop, v_drop))
    return {"dense": dense, "target": TARGET, "requested_removed": delta,
            "exact_native_attention_only_solutions_with_layer_uniform_head_counts": options,
            "balanced_one_layer_plane_budget_step": step, "nearest_balanced_params": matched,
            "nearest_balanced_params_difference": matched - TARGET,
            "next_larger_balanced_params": matched + step,
            "nearest_balanced_deleted_coordinates_per_head_summed_over_layers": drop_nearest * 2,
            "nearest_balanced_params_example_8_aligned": {"width_96_layers": 11, "width_104_layers": 21},
            "nearest_balanced_kv_retention": 1 - drop_nearest * 2 / (32 * DIM)}


def batch():
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    old = list(read_jsonl(CORPUS))
    rows = [(x["id"], tokenizer.encode(x["text"], add_special_tokens=False).ids[:STEPS]) for x in old[4:16]]
    rows = [(name, ids) for name, ids in rows if len(ids) == STEPS][:6]
    if len({k for k, _ in rows}) != 6:
        raise ValueError("Expected two fitting excerpts and four distinct replay excerpts")
    return torch.tensor([ids for _, ids in rows]), [name for name, _ in rows]


def rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def split(x, width=DIM):
    return x.reshape(*x.shape[:2], HEADS, width).transpose(1, 2)


def select_heads(x, indices):
    return x.gather(-1, indices[None, :, None].expand(*x.shape[:-1], indices.shape[-1]))


def rms(x, gain, eps):
    z = x.float()
    return (gain * (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps))).to(x.dtype)


def discrepancy(left, right):
    change = (left - right).double()
    return {"max_abs": float(change.abs().max()), "relative_frobenius": float(change.norm() / left.double().norm())}


def layer_audit(attn, hidden, cos, sin):
    bf_q = attn.q_proj(hidden).contiguous()
    bf_k = attn.k_proj(hidden).contiguous()
    bf_v = attn.v_proj(hidden).contiguous()
    q, k = (split(n(p)) for n, p in ((attn.q_norm, bf_q), (attn.k_norm, bf_k)))
    rope_q, rope_k = (rotary(t, cos[:, None], sin[:, None]) for t in (q, k))
    score = (rope_q[:2].float().square() + rope_k[:2].float().square()).sum((0, 2))
    score = score.reshape(HEADS, 2, DIM // 2).sum(1)
    pairs = score.argsort(dim=-1, descending=True, stable=True)[:, :WIDTH // 2].sort(dim=-1).values
    ix = torch.cat((pairs, pairs + DIM // 2), dim=-1)
    flat_ix = (torch.arange(HEADS)[:, None] * DIM + ix).flatten()
    thin_cos, thin_sin = (select_heads(t[2:, None].expand(-1, HEADS, -1, -1), ix) for t in (cos, sin))
    full_width = [t[2:].double() for t in (q, k)]
    full_cos, full_sin = [t[2:, None].double() for t in (cos, sin)]
    exact = [select_heads(rotary(t, full_cos, full_sin), ix) for t in full_width]
    restricted = [rotary(select_heads(t, ix), thin_cos.double(), thin_sin.double()) for t in full_width]
    scale = DIM ** -0.5
    oracle_scores = exact[0] @ exact[1].mT * scale
    compact_scores = restricted[0] @ restricted[1].mT * scale
    causal = torch.ones(STEPS, STEPS, dtype=torch.bool).tril()
    prob = compact_scores.masked_fill(~causal, -float("inf")).softmax(-1)
    norms = (attn.q_norm, attn.k_norm)
    raw_sliced = [t[2:, :, flat_ix] for t in (bf_q, bf_k)]
    raw_projected = [F.linear(hidden[2:], p.weight[flat_ix]) for p in (attn.q_proj, attn.k_proj)]

    def reduced(qk, gains):
        return [rotary(split(rms(t, gain, n.variance_epsilon), WIDTH), thin_cos, thin_sin)
                for t, n, gain in zip(qk, norms, gains, strict=True)]

    original_gains = [n.weight[flat_ix] for n in norms]
    norm_only_q, norm_only_k = reduced(raw_sliced, original_gains)
    norm_only_scores = norm_only_q.double() @ norm_only_k.double().mT * scale
    thin_norm_q, thin_norm_k = reduced(raw_projected, original_gains)
    native_scores = thin_norm_q.double() @ thin_norm_k.double().mT * scale
    bf16_oracle_scores = select_heads(rope_q[2:], ix).double() @ select_heads(rope_k[2:], ix).double().mT * scale
    fit_target = [select_heads(t[:2], ix).transpose(1, 2).flatten(-2).double() for t in (q, k)]
    fit_projected = [F.linear(hidden[:2], p.weight[flat_ix]) for p in (attn.q_proj, attn.k_proj)]
    fit_prediction = [rms(t, gain, n.variance_epsilon).double()
                      for t, gain, n in zip(fit_projected, original_gains, norms, strict=True)]
    fit_scales = [(a * b).sum() / b.square().sum() for a, b in zip(fit_target, fit_prediction, strict=True)]
    fit_gains = [(gain.double() * s).to(torch.bfloat16) for gain, s in zip(original_gains, fit_scales, strict=True)]
    fit_q, fit_k = reduced(raw_projected, fit_gains)
    fit_scores = fit_q.double() @ fit_k.double().mT * scale
    native_prob = native_scores.masked_fill(~causal, -float("inf")).softmax(-1)
    native_kl = torch.special.xlogy(prob, prob) - torch.special.xlogy(prob, native_prob)
    v_fit = split(bf_v[:2]).transpose(0, 1).reshape(HEADS, -1, DIM).double()
    basis = torch.linalg.eigh(v_fit.mT @ v_fit).eigenvectors[:, :, -WIDTH:]
    h = hidden[2:].double()
    v_weight = attn.v_proj.weight.double().reshape(HEADS, DIM, HIDDEN)
    o_weight = attn.o_proj.weight.double().reshape(HIDDEN, HEADS, DIM).permute(1, 0, 2)
    folded_v = basis.mT @ v_weight
    folded_o = o_weight @ basis
    v_high = split(F.linear(h, v_weight.flatten(0, 1)))
    v_low = split(F.linear(h, folded_v.flatten(0, 1)), WIDTH)
    value_dense_reference = F.linear(((prob @ (v_high @ basis @ basis.mT)).transpose(1, 2)).flatten(-2),
                                     attn.o_proj.weight.double())
    value_folded = F.linear((prob @ v_low).transpose(1, 2).flatten(-2), folded_o.transpose(0, 1).flatten(1))
    v_bf16_folded = split(F.linear(hidden[2:], folded_v.flatten(0, 1).to(torch.bfloat16)), WIDTH)
    bf16_result = F.linear(F.scaled_dot_product_attention(thin_norm_q, thin_norm_k, v_bf16_folded,
                                                         is_causal=True, scale=scale).transpose(1, 2).flatten(-2),
                          folded_o.transpose(0, 1).flatten(1).to(torch.bfloat16))
    native_unrounded = F.linear((native_prob @ v_low).transpose(1, 2).flatten(-2), folded_o.transpose(0, 1).flatten(1))
    cache = DynamicCache()
    for part in (slice(0, 64), slice(64, STEPS)):
        keys, values = cache.update(thin_norm_k[:, :, part], v_bf16_folded[:, :, part], 0)
    if not keys.equal(thin_norm_k) or not values.equal(v_bf16_folded):
        raise ValueError("The CPU cache did not store the exact compact K/V tensors")
    gains = []
    for raw, n in ((bf_q, attn.q_norm), (bf_k, attn.k_norm)):
        eps = n.variance_epsilon
        ratio = ((raw[2:].float().square().mean(-1) + eps)
                 / (raw[2:, :, flat_ix].float().square().mean(-1) + eps)).sqrt().flatten()
        gains.append(torch.quantile(ratio, torch.tensor([0., .05, .5, .95, 1.])).tolist())
    return {"native_layer": attn.layer_idx, "attention_type": attn.attention_type,
            "kept_qk_planes_by_head": pairs.tolist(), "qk_phase_folding_fp64": discrepancy(oracle_scores, compact_scores),
            "value_output_folding_fp64": discrepancy(value_dense_reference, value_folded),
            "different_rms_bf16_logits_on_causal_entries": discrepancy(bf16_oracle_scores[:, :, causal],
                                                                       norm_only_scores[:, :, causal]),
            "physical_native_uncalibrated_bf16_logits_vs_teacher_rms": discrepancy(
                bf16_oracle_scores[:, :, causal], native_scores[:, :, causal]),
            "physical_native_calibrated_bf16_logits_vs_teacher_rms": discrepancy(
                bf16_oracle_scores[:, :, causal], fit_scores[:, :, causal]),
            "fitted_gain_scales_qk": [float(s) for s in fit_scales],
            "sliced_vs_projected_qk_bf16": [discrepancy(a.float(), b.float()) for a, b in zip(raw_sliced, raw_projected)],
            "different_rms_output_fp64_value_fold": discrepancy(value_folded, native_unrounded),
            "bf16_native_vs_retained_rms_fp64_fold": discrepancy(native_unrounded, bf16_result.double()),
            "retained_RMS_score_scale_Q_K_q0_q5_q50_q95_q100": gains,
            "different_rms_attention_kl_mean": float(native_kl.sum(-1).mean()),
            "native_effective_cache_shape_qk_and_v": [list(keys.shape), list(values.shape)]}


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    config = Olmo3Config.from_pretrained(SOURCE)
    config._attn_implementation = "sdpa"
    local = Olmo3RotaryEmbedding(olmo_sliding_rotary_config(config) or config, device="cpu")
    full = Olmo3RotaryEmbedding(config, device="cpu")
    index_path = SOURCE / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shard = SOURCE / index["weight_map"]["model.embed_tokens.weight"]
    shard_hash = sha256(shard)
    if shard_hash != "0490d6668e613a29b23367e3a7aa9cc6aced3d162694445bb969ed7622b3c4e2":
        raise ValueError("Expected the original public OLMo 3 7B base first shard")
    ids, names = batch()
    pos = torch.arange(STEPS).expand(len(names), -1)
    groups = {"original_replay": (0, 1, 2, 3), "independent_norm_control": (0, 1, 4, 5)}
    reports = {g: [] for g in groups}
    train_replay = {"fit": names[:2], "original_replay": names[2:4],
                    "independent_norm_control": names[4:6], "token_ids": ids.tolist()}
    with safe_open(shard, framework="pt", device="cpu") as f:
        hidden = f.get_tensor("model.embed_tokens.weight")[ids]
        for i in range(max(AUDIT_LAYERS) + 1):
            prefix = f"model.layers.{i}."
            weights = {k.removeprefix(prefix): f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
            with torch.device("meta"):
                layer = Olmo3DecoderLayer(config, i)
            layer.load_state_dict(weights, strict=True, assign=True)
            layer.eval()
            rope = full if config.layer_types[i] == "full_attention" else local
            cos, sin = rope(hidden, pos)
            if i in AUDIT_LAYERS:
                for group, rows in groups.items():
                    rows = list(rows)
                    report = layer_audit(layer.self_attn, hidden[rows], cos[rows], sin[rows])
                    reports[group].append(report)
                    print(i, group, report["physical_native_uncalibrated_bf16_logits_vs_teacher_rms"],
                          report["physical_native_calibrated_bf16_logits_vs_teacher_rms"], flush=True)
            if i < max(AUDIT_LAYERS):
                hidden = layer(hidden, position_ids=pos, position_embeddings=(cos, sin))
    return {"budget": parameter_budget(index["metadata"]["total_parameters"]), "layer_audits": reports,
            "training_excerpt_provenance": train_replay,
            "sha256": {str(p): sha256(p) for p in (Path(__file__), CORPUS, index_path,
                                                    SOURCE / "tokenizer.json", SOURCE / "config.json")}
                      | {str(shard): shard_hash}, "tested_width": WIDTH, "scope": "CPU native layer and KV parity"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, run())
