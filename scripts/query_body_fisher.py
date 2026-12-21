"""Select exact-budget Q/K planes with one passage and analytic attention derivatives."""

import argparse
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

import torch
from query_layered_frontier import analysis, write_student
from query_pair_reference import select_planes
from query_plane_frontier import BASE_GAIN, normalized_logit_energy, projection_names
from safetensors.torch import save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import read_jsonl, sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump, load

NET_ROWS = 106905
RANK = 9
LENGTHS = (128, 512)
BASE_METHODS = ("activation512", "fisher512", "value512", "hybrid512", "hybrid128")
METHODS = (*BASE_METHODS, "exact512", "exactall512", "fisheract512")


def token_record(tokenizer, folder, longest):
    name = "wiki_train"
    path = folder / (name + ".jsonl")
    expected = json.loads((folder / "manifest.json").read_text())[name]["sha256"]
    if sha256(path) != expected:
        raise ValueError("Unexpected calibration document corpus")
    row = next(iter(read_jsonl(path)))
    ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:longest]
    if len(ids) != longest:
        raise ValueError(f"The fixed first training document must have at least {longest} tokens")
    return ids, {
        "dataset": str(path), "dataset_sha256": expected, "doc_id": row["id"],
        "selection": "first frozen WikiText-2 train document, prefix only", "teacher_forward_tokens": longest,
        "token_ids_sha256": {str(n): hashlib.sha256(json.dumps(ids[:n], separators=(",", ":")).encode()).hexdigest()
                             for n in LENGTHS if n <= longest},
    }


def attention_derivatives(probabilities, delta, values):
    """Fisher quadratic and projected-value derivative for all planes."""
    mean = (probabilities[..., None] * delta).sum(2)
    variance = (probabilities[..., None] * delta.square()).sum(2) - mean.square()
    expected = probabilities @ values
    covariance = (probabilities[..., None] * delta).transpose(-1, -2) @ values[:, None]
    covariance -= mean[..., None] * expected[:, :, None]
    return variance.clamp_min(0), covariance


def attention_kl(log_probability, probabilities, delta):
    shifted = log_probability[..., None] - delta
    return (torch.logsumexp(shifted, dim=2) + (probabilities[..., None] * delta).sum(2)).clamp_min(0)


def output_geometry(hidden, proj, norm, heads):
    gain = norm.weight.float()
    hidden = hidden.float()
    width = hidden.shape[-1]
    energy = hidden.square().sum(-1) + width * norm.variance_epsilon
    weighted_hidden = hidden * gain.square()
    weight = proj.weight.float()
    by_head = weight.view(width, heads, -1).permute(1, 0, 2)
    gram = (by_head * gain.square()[None, :, None]).mT @ by_head
    radial = (hidden @ weight).reshape(len(hidden), heads, -1).transpose(0, 1)
    weighted_radial = (weighted_hidden @ weight).reshape(len(hidden), heads, -1).transpose(0, 1)
    return gram, radial, weighted_radial, (weighted_hidden * hidden).sum(-1), energy, width


def output_metric(response, geometry, lower, upper):
    """Exact squared per-head derivative through the shared output RMSNorm."""
    gram, radial, weighted_radial, radial_sq, energy, width = geometry
    energy = energy[lower:upper]
    coefficient = (response * radial[:, lower:upper, None]).sum(-1) / energy[None, :, None]
    direct = ((response @ gram[:, None]) * response).sum(-1)
    cross = (response * weighted_radial[:, lower:upper, None]).sum(-1)
    return ((direct - 2 * coefficient * cross + coefficient.square() * radial_sq[None, lower:upper, None])
            * (width / energy)[None, :, None]).clamp_min(0)


def layer_scores(block, normalized, position, output, chunk, needs_exact):
    attn = block.self_attn
    _batch, length, width = output.shape
    heads = width // attn.head_dim
    planes = attn.head_dim // 2
    q, k, v = [normalized[name].view(1, length, heads, attn.head_dim).transpose(1, 2)
               for name in ("q", "k", "v")]
    cos, sin = position
    rope_energy = (cos[0, 0, 0].float().square() + sin[0, 0, 0].float().square()).item()
    reference_q, reference_k = apply_rotary_pos_emb(q, k, cos, sin)
    q_mask = attn.q_norm.weight.abs().view(1, heads, 1, attn.head_dim) >= BASE_GAIN
    k_mask = attn.k_norm.weight.abs().view(1, heads, 1, attn.head_dim) >= BASE_GAIN
    base_q, base_k = apply_rotary_pos_emb(q * q_mask, k * k_mask, cos, sin)
    base_q, base_k = base_q[0].float(), base_k[0].float()
    keys = reference_k[0].float()
    positions = torch.arange(length, device=q.device)
    feature = v[0].float()
    fisher = torch.zeros(heads, length, planes, device=q.device)
    value = torch.zeros_like(fisher)
    if needs_exact:
        exact = torch.zeros_like(fisher)
        exact_all = torch.zeros_like(fisher)
    geometry = output_geometry(output[0], attn.o_proj, block.post_attention_layernorm, heads)
    for lower in range(0, length, chunk):
        upper = min(lower + chunk, length)
        index = positions[lower:upper]
        causal = positions[None] <= index[:, None]
        if attn.sliding_window:
            causal &= positions[None] > index[:, None] - attn.sliding_window
        body = causal & (positions[None] > 0) & (positions[None] < index[:, None])
        logits = (reference_q[0, :, lower:upper].float() @ keys.mT) * attn.scaling
        masked = logits.masked_fill(~causal, -torch.inf)
        probabilities = masked.softmax(-1)
        q0, q1 = base_q[:, lower:upper].chunk(2, dim=-1)
        k0, k1 = base_k.chunk(2, dim=-1)
        perturbation = (q0[..., None, :] * k0[:, None] + q1[..., None, :] * k1[:, None]) * attn.scaling
        if needs_exact:
            log_probability = masked.double().log_softmax(-1)
            exact_probability = log_probability.exp()
            exact_all[:, lower:upper] = attention_kl(log_probability, exact_probability, perturbation)
        perturbation *= body[None, :, :, None]
        if needs_exact:
            exact[:, lower:upper] = attention_kl(log_probability, exact_probability, perturbation)
        score, response = attention_derivatives(probabilities, perturbation, feature)
        fisher[:, lower:upper] = score
        value[:, lower:upper] = output_metric(response, geometry, lower, upper)
    result = {}
    for n in LENGTHS:
        if n > length:
            continue
        energy = q[:, :, :n].float().square() + k[:, :, :n].float().square()
        result[f"activation{n}"] = (energy.view(heads, n, 2, planes).sum(dim=(1, 2)) * rope_energy / n).cpu()
        result[f"fisher{n}"] = fisher[:, 2:n].mean(1).cpu()
        result[f"value{n}"] = value[:, 2:n].mean(1).cpu()
        if needs_exact:
            result[f"exact{n}"] = exact[:, 2:n].mean(1).cpu()
            result[f"exactall{n}"] = exact_all[:, :n].mean(1).cpu()
    return result


def empirical_scores(model, ids, chunk, needs_exact):
    observations = []
    hooks = []
    for block in model.model.layers:
        state = {}
        for name, projection in (("q", block.self_attn.q_norm), ("k", block.self_attn.k_norm),
                                 ("v", block.self_attn.v_proj)):
            def capture(_mod, _args, result, *, key=name, target=state):
                target[key] = result
            hooks.append(projection.register_forward_hook(capture))
        def collect(_mod, _args, kwargs, result, *, target=state, layer=block):
            observations.append(layer_scores(layer, target, kwargs["position_embeddings"], result[0], chunk, needs_exact))
            target.clear()
        hooks.append(block.self_attn.register_forward_hook(collect, with_kwargs=True))
    try:
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {name: torch.stack([layer[name] for layer in observations]).double() for name in observations[0]}


def cross6_prior(evidence):
    raw, gains = evidence["raw"], evidence["gains"]
    base = gains.abs() < BASE_GAIN
    remaining = ~base
    denominator = raw.sum(dim=(2, 3, 4), keepdim=True)
    cross, cosine = evidence["cross"], evidence["phase_cos"]
    local = normalized_logit_energy(raw, gains, denominator, remaining, cross, cosine)
    full = normalized_logit_energy(raw, gains, denominator, torch.ones_like(base), cross, cosine)
    fraction = (raw * remaining / denominator).sum(dim=3)
    guard = 0.5 * (fraction[:, 0].square() + fraction[:, 1].square()) * full.sum(dim=(1, 2))[:, None, None]
    priority = (local + guard) * (evidence["layer_gain"] * evidence["cross_factor"])[:, :, None]
    return priority, base


def verified_bound(prior, empirical, allowed):
    """Normalize units over all eligible planes and limit each reweighting to [1/4, 4]."""
    p = prior / prior[allowed].sum().clamp_min(1e-30)
    e = empirical / empirical[allowed].sum().clamp_min(1e-30)
    return ((e + 1e-30) / (p + 1e-30)).clamp(0.0625, 16).sqrt()


def load_masks(cfg, base):
    original = torch.ones_like(base)
    for j, name in enumerate(PROJECTION_CONFIGS.values()):
        for i, item in enumerate(cfg[name]):
            original[i, j].view(-1)[item["keep"]] = False
    return original


def export(args, name, score, source, state, base, cross_mask, calibration, usage=None):
    mask, selected = select_planes(score, base, args.net_rows, RANK)
    same = (mask & cross_mask).sum()
    either = (mask | cross_mask).sum()
    cfg = deepcopy(source)
    live = state.copy()
    for key in PROJECTION_CONFIGS.values():
        cfg[key] = []
    for i, layer in enumerate(projection_names(cfg["num_hidden_layers"])):
        for j, (role, prefix) in enumerate(zip(PROJECTION_CONFIGS, layer, strict=True)):
            weight, gain = [live[prefix + suffix].to(args.device) for suffix in ("_proj.weight", "_norm.weight")]
            matrix, retained_gain, keep = query_weights(weight, gain, mask[i, j].flatten().to(args.device),
                                                         RANK, args.seed + i, True)
            live[prefix + "_proj.weight"] = matrix.cpu().contiguous()
            live[prefix + "_norm.weight"] = retained_gain.cpu().contiguous()
            cfg[PROJECTION_CONFIGS[role]].append({"keep": keep.tolist(), "rank": RANK, "diagonal": True})
    parameters = sum(p.numel() for p in live.values())
    original = sum(p.numel() for p in state.values())
    if original != 7298011136 or parameters != original - args.net_rows * cfg["hidden_size"]:
        raise ValueError("Actual student does not match its fixed parameter budget")
    path = args.output / name
    digest = write_student(live, cfg, args.teacher, path)
    dump(path / "mapping.json", {
        "variant": name, "model_sha256": digest, "parameters": parameters, "net_qk_rows": args.net_rows,
        "original_parameters": 7298011136, "rms_rank": RANK,
        "frozen_cross6_mapping_sha256": sha256(args.reference / "mapping.json"),
        "calibration_tokens": int(name[-3:]), "forward_passes": 1, "backward_steps": 0, "optimizer_steps": 0,
        **(usage or {}),
        "calibration": calibration, "additional_planes": int(selected.sum()),
        "mask_jaccard_against_cross6": float(same / either), "seed": args.seed,
        "score_sha256": file_hash(args.output / "plane_scores.safetensors"),
        "rows_removed_per_layer": mask.sum((1, 2, 3, 4)).tolist(),
    })
    print("EXPORTED", name, parameters, flush=True)


@torch.inference_mode()
def run(args):
    model, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    model.requires_grad_(False)
    config = json.loads((args.teacher / "config.json").read_text())
    if (config["model_type"], config["num_attention_heads"], config["num_key_value_heads"]) != ("olmo3", 32, 32):
        raise ValueError("Expected OLMo 3 7B with standard multihead attention")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reuse_scores:
        from safetensors.torch import load_file

        scores = load_file(args.output / "plane_scores.safetensors")
        record = json.loads((args.output / "calibration.json").read_text())
    else:
        ids, record = token_record(tokenizer, args.calibration, max(int(name[-3:]) for name in args.variants))
        begin = time.monotonic()
        scores = empirical_scores(model, ids, args.query_chunk, any(name.startswith("exact") for name in args.variants))
        record["analytic_score_seconds"] = time.monotonic() - begin
        begin = time.monotonic()
        prior, base = cross6_prior(analysis(model, 2048, True))
        scores["prior"], scores["base"] = prior, base
        record["weight_prior_seconds"] = time.monotonic() - begin
        eligible = (~base).any(dim=(1, 3))
        for n in LENGTHS:
            if n > len(ids):
                continue
            fisher = verified_bound(prior, scores[f"fisher{n}"], eligible)
            value = verified_bound(prior, scores[f"value{n}"], eligible)
            scores[f"hybrid{n}"] = prior * (fisher * value).sqrt()
            empirical, activation = scores[f"fisher{n}"], scores[f"activation{n}"]
            f_mass = empirical / empirical[eligible].sum().clamp_min(1e-30)
            a_mass = activation / activation[eligible].sum().clamp_min(1e-30)
            scores[f"fisheract{n}"] = (f_mass + 1e-20).pow(0.75) * (a_mass + 1e-20).pow(0.25)
        save_file({name: value.contiguous() for name, value in scores.items()}, args.output / "plane_scores.safetensors")
        dump(args.output / "calibration.json", record)
        print("SCORED", record, flush=True)
    state = {name: tensor.cpu().contiguous() for name, tensor in model.state_dict().items()}
    del model
    torch.cuda.empty_cache()
    base = scores["base"]
    cross_mask = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    reproduced, _ = select_planes(scores["prior"], base, NET_ROWS, RANK)
    if not torch.equal(cross_mask, reproduced):
        raise ValueError("The weight-only prior did not exactly reproduce the frozen cross6 support")
    for name in args.variants:
        export(args, name, scores[name], config, state, base, cross_mask, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--reference", type=Path, default=Path("/tmp/dry_disutil_20261218/query_layered_frontier/cross6"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=METHODS, default=list(BASE_METHODS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--net-rows", type=int, default=NET_ROWS)
    parser.add_argument("--query-chunk", type=int, default=8)
    parser.add_argument("--reuse-scores", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
