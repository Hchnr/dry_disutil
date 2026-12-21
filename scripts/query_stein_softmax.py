"""Measure finite-window Gaussian attention means and cross6 branch perturbations."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from query_layered_frontier import attention_moments, attention_self_mass, policy
from safetensors import safe_open
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import read_jsonl, sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import CompactProjection
from drydistill.single_probe import load
from drydistill.weight_moments import embedding_gaussian, ff_metric_and_residual, quadrature, swiglu_moments


def rotation(a, cos, sin):
    left, right = a.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def finite_weights(mean, deviation, fixed_logits, noise):
    """Only scalar logits are sampled. The value integral is analytic by Stein."""
    context = mean.unsqueeze(0) + deviation.unsqueeze(0) * noise
    fixed = fixed_logits.unsqueeze(0).expand(context.shape[0], -1, -1)
    probabilities = torch.cat((context, fixed), dim=-1).softmax(-1)
    context_p = probabilities[..., :mean.shape[-1]]
    context_mass = (context_p * (1 - context_p)).mean(0)
    return context_mass, probabilities[..., mean.shape[-1]:].mean(0)


def tilt_weights(mean, variance, self_logit):
    probability = torch.cat((mean + 0.5 * variance, self_logit[:, None]), dim=-1).softmax(-1)
    return probability[..., :-1], probability[..., -1]


def summary(a, b, scale):
    actual, prediction = a.flatten().double(), b.flatten().double()
    square = actual.square().sum().clamp_min(1e-30)
    pred_square = prediction.square().sum().clamp_min(1e-30)
    return {
        "actual_rms": float((square / actual.numel()).sqrt()),
        "predicted_rms": float((pred_square / actual.numel()).sqrt()),
        "actual_branch_fraction": float((square / scale.double().square().sum().clamp_min(1e-30)).sqrt()),
        "prediction_scale": float((pred_square / square).sqrt()),
        "relative_vector_error": float(((prediction - actual).square().sum() / square).sqrt()),
        "cosine": float(torch.dot(actual, prediction) / (square * pred_square).sqrt()),
        "signed_r2": float(1 - (prediction - actual).square().sum() / square),
    }


def save_rows(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def toy(device, samples):
    rows = []
    rng = torch.Generator(device=device).manual_seed(20261218)
    for n in (16, 2048):
        phase = torch.linspace(0, 2.5, n, device=device)
        covariance = torch.tensor([1.0, 0.5, 2.0, 0.2], device=device).sqrt()
        angle = torch.stack((phase.cos(), phase.sin(), (0.4 * phase).cos(), (0.4 * phase).sin()), dim=-1)
        angle = angle / (angle * covariance).norm(dim=-1, keepdim=True)
        for strength in (0.3, 3.0):
            a = angle * strength
            aca = (a * covariance).square().sum(-1)
            value_response = a * covariance.square()
            self_logit = torch.tensor([[0.7]], device=device)
            self_value = torch.tensor([0.7, -0.2, 0.5, 0.1], device=device)
            direct = torch.zeros(4, dtype=torch.float64, device=device)
            stein = torch.zeros_like(direct)
            pair_count = torch.zeros((), dtype=torch.float64, device=device)
            for count in torch.empty(samples, device=device).split(256):
                x = torch.randn((len(count), n, 4), generator=rng, device=device) * covariance
                score = (x * a).sum(-1)
                p = torch.cat((score, self_logit.expand(len(count), -1)), dim=-1).softmax(-1)
                fixed = p[:, [-1]] * self_value
                direct += ((p[:, :-1, None] * x).sum(1) + fixed).sum(0, dtype=torch.float64)
                deriv = p[:, :-1] * (1 - p[:, :-1])
                stein += (deriv @ value_response + fixed).sum(0, dtype=torch.float64)
                pair_count += p[:, :-1].square().sum(dtype=torch.float64)
            actual = direct / samples
            derivative = stein / samples
            tilt_p, self_p = tilt_weights(torch.zeros_like(aca)[None], aca[None], self_logit.flatten())
            tilt = (tilt_p @ value_response + self_p[:, None] * self_value).flatten()
            for name, pred in (("finite_stein", derivative), ("infinite_tilt", tilt)):
                rows.append({
                    "window": n, "logit_sd": strength, "method": name, "samples": samples,
                    "context_collision_mass": float(pair_count / samples), **summary(actual, pred, actual),
                })
    return rows


def teacher_snapshots(net, tokens, layers):
    storage = {}

    def input_record(index):
        def hook(_module, _args, kwargs):
            storage[index] = (kwargs["hidden_states"].detach(), kwargs["position_embeddings"])
        return hook

    def output_record(index):
        def hook(_module, _args, results):
            storage[index] += (results[0].detach(),)
        return hook

    with olmo_layer_rope(net):
        handles = []
        for i in layers:
            attn = net.model.layers[i].self_attn
            handles.append(attn.register_forward_pre_hook(input_record(i), with_kwargs=True))
            handles.append(attn.register_forward_hook(output_record(i)))
        try:
            net.model(input_ids=tokens, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
    return storage


def checkpoint_variant(archive, cfg, attn, h, layer, name):
    prefix = f"model.layers.{layer}.self_attn.{name}"
    original = getattr(attn, f"{name}_proj").weight
    items = cfg["compact_query" if name == "q" else "compact_key"][layer]
    weight = archive.get_tensor(prefix + "_proj.weight").to(h.device)
    gain = archive.get_tensor(prefix + "_norm.weight").to(h.device)
    compact = CompactProjection(
        h.shape[-1], h.shape[-1], items["keep"], items["rank"], h.device, weight.dtype, items["diagonal"],
    )
    compact.weight.copy_(weight)
    if not torch.equal(weight[: len(items["keep"])], original[compact.keep]):
        raise ValueError(f"Physical cross6 rows differ from the retained teacher rows in {prefix}")
    return compact(h), gain, weight


def normal(projected, gain, epsilon):
    output = projected.float()
    return ((output * (output.square().mean(-1, keepdim=True) + epsilon).rsqrt()) * gain).to(projected.dtype)


def key_statistics(key, gain, value, x, compact):
    scaled = key * gain.flatten()[:, None]
    energy_weights = key if compact is None else compact[:-1].float()
    second = (energy_weights @ x.covariance * energy_weights).sum() + (energy_weights @ x.mean).square().sum()
    if compact is not None:
        second += torch.dot(compact[-1].float().square(), x.covariance.diag() + x.mean.square())
    scale = (second / len(key) + 1e-6).clamp_min(1e-12).rsqrt()
    v = value @ x.mean
    weight = scaled.view(*gain.shape, key.shape[-1]) * scale
    return weight @ x.mean, (weight @ x.covariance) @ weight.mT, ((value @ x.covariance) @ weight.mT), v


def model_context(context_q, values, stats, omega, multiplier, lag, noise, observed_p, observed_logits):
    m, s, v_cross, mv = stats
    phase = lag[:, None] * omega[None]
    relative_q = rotation(context_q[:, None], phase.cos(), phase.sin()) * (multiplier**2 / math.sqrt(len(context_q[0])))
    mu = (relative_q * m[:, None]).sum(-1)
    var = ((relative_q @ s) * relative_q).sum(-1).clamp_min(0)
    response = relative_q @ v_cross.mT
    self_logit = observed_logits[:, -1]
    exact, exact_self = finite_weights(mu, var.sqrt(), self_logit[:, None], noise)
    tilt, tilt_self = tilt_weights(mu, var, self_logit)
    averaged = exact.mean(-1, keepdim=True).expand_as(exact)
    observed = observed_p[:, :-1] * (1 - observed_p[:, :-1])
    prediction = {}
    for key, p, own in (
        ("finite_stein", exact, exact_self[:, 0]), ("infinite_tilt", tilt, tilt_self),
        ("uniform_phase", averaged, exact_self[:, 0]), ("observed_probabilities", observed, observed_p[:, -1]),
    ):
        prediction[key] = mv + (values[:, -1] - mv) * own[:, None] + (p[..., None] * response).sum(1)
    fixed = observed_logits[:, [0, -1]]
    suffix_p, fixed_p = finite_weights(mu[:, 1:], var[:, 1:].sqrt(), fixed, noise[..., 1:])
    prediction["observed_first_token"] = (
        mv + ((values[:, [0, -1]] - mv[:, None]) * fixed_p[..., None]).sum(1)
        + (suffix_p[..., None] * response[:, 1:]).sum(1)
    )
    return prediction, mu, var


def branch_diagnostics(net, block, snapshot, x, archive, cfg, index, omega, multiplier, args):
    h, position_embeddings, runtime_output = snapshot
    attn, norm = block.self_attn, block.post_attention_layernorm
    dimensions = (-1, net.config.num_attention_heads, attn.head_dim)
    q, k, v = (getattr(attn, name + "_proj")(h) for name in ("q", "k", "v"))
    qc, gq, _ = checkpoint_variant(archive, cfg, attn, h, index, "q")
    kc, gk, kc_weight = checkpoint_variant(archive, cfg, attn, h, index, "k")
    q_states = [
        attn.q_norm(q), normal(q, gq, attn.q_norm.variance_epsilon), normal(qc, gq, attn.q_norm.variance_epsilon),
    ]
    k_states = [
        attn.k_norm(k), normal(k, gk, attn.k_norm.variance_epsilon), normal(kc, gk, attn.k_norm.variance_epsilon),
    ]
    k_weight = attn.k_proj.weight.float()
    v_weight = attn.v_proj.weight.float().view(net.config.num_attention_heads, attn.head_dim, -1)
    statistics = [
        key_statistics(k_weight, gain.float().view(dimensions[1:]), v_weight, x, weights)
        for gain, weights in ((attn.k_norm.weight, None), (gk, None), (gk, kc_weight))
    ]
    def reshape_heads(states):
        return states.reshape(*h.shape[:2], *dimensions[1:]).transpose(1, 2)

    v = reshape_heads(v)
    q_states = [reshape_heads(q) for q in q_states]
    rotated = [
        apply_rotary_pos_emb(q, reshape_heads(k), *position_embeddings)
        for q, k in zip(q_states, k_states, strict=True)
    ]
    window = attn.sliding_window or h.shape[1]
    rng = torch.Generator(device=h.device).manual_seed(20261218 + index)
    rows, components, runtime = [], [], []
    for length in args.windows:
        for doc in range(len(h)):
            last = length - 1
            start = max(0, length - window)
            lag = torch.arange(last - start, -1, -1, device=h.device, dtype=torch.float32)
            noise = torch.randn(args.draws, dimensions[1], len(lag) - 1, device=h.device, generator=rng)

            def output(x):
                return attn.o_proj(x.reshape(-1).to(h.dtype)).float()

            analysis = []
            for qs, (qr, kr), prior in zip(q_states, rotated, statistics, strict=True):
                query = qs[doc, :, last].float()
                keys = kr[doc, :, start:length]
                values = v[doc, :, start:length]
                q_rot = qr[doc, :, last:last + 1]
                logits = (q_rot.float() * keys.float()).sum(-1) * attn.scaling
                probs = logits.softmax(-1)
                real = output(F.scaled_dot_product_attention(q_rot, keys, values, scale=attn.scaling))
                maps, _, variance = model_context(
                    query, values.float(), prior, omega, multiplier, lag[:-1], noise, probs, logits,
                )
                analysis.append((real, {name: output(val) for name, val in maps.items()}, variance, probs))
            ref, prior, _, reference_p = analysis[0]
            measured = runtime_output[doc, last].float()
            runtime.append({
                "layer": index + 1, "window": length, "doc": doc,
                "branch_replay_relative_rms": ((ref - measured).norm() / measured.norm().clamp_min(1e-30)).item(),
            })
            for mode, entry in zip(("dense_denominator", "physical_cross6"), analysis[1:], strict=True):
                candidate, maps, variance, probabilities = entry
                delta = ref - candidate
                candidate_post = norm(candidate.to(h.dtype)).float()
                ref_post = norm(ref.to(h.dtype)).float()
                contributions = (reference_p - probabilities)[..., None] * values
                fine = attn.o_proj.weight.float()
                complete = fine @ contributions.sum(1).flatten()
                for segment, s in (
                    ("first_visible", contributions[:, 0]), ("self", contributions[:, -1]),
                    ("body", contributions[:, 1:-1].sum(1)),
                ):
                    part = fine @ s.flatten()
                    components.append({
                        "layer": index + 1, "window": length, "doc": doc, "mode": mode, "segment": segment,
                        "starts_at_position_zero": start == 0, **summary(complete, part, ref),
                    })
                for name, predicted in maps.items():
                    correction = prior[name] - predicted
                    corrected_post = norm((candidate + correction).to(h.dtype)).float() - candidate_post
                    for location, true, pred, scale in (
                        ("pre_rms", delta, correction, ref),
                        ("post_rms", ref_post - candidate_post, corrected_post, ref_post),
                    ):
                        rows.append({
                            "layer": index + 1, "window": length, "doc": doc, "mode": mode, "method": name,
                            "location": location, "predicted_logit_sd": variance.mean().sqrt().item(),
                            **summary(true, pred, scale),
                        })
    return rows, components, runtime


@torch.inference_mode()
def audit(args):
    net, tokenizer = load("teacher", {"models": {"teacher": {"path": str(args.teacher)}}}, args.device)
    model = net.model
    device = model.embed_tokens.weight.device
    cfg = json.loads((args.student / "config.json").read_text())
    if cfg["model_type"] != "olmo3" or cfg["intermediate_size"] != net.config.intermediate_size:
        raise ValueError("Expected the FFN-intact cross6 checkpoint")
    docs = sorted(read_jsonl(args.data), key=lambda r: hashlib.sha256(("stein/" + r["id"]).encode()).digest())
    sequence_length = max(args.windows)
    ids, cohort = [], []
    for doc in docs:
        tokenized = tokenizer.encode(doc["text"], add_special_tokens=False).ids
        if len(tokenized) >= sequence_length:
            ids.append(tokenized[:sequence_length])
            cohort.append(doc["id"])
        if len(ids) == args.documents:
            break
    if len(ids) != args.documents:
        raise ValueError("Insufficient fixed-length development sequences")
    chosen = {i - 1 for i in args.layers}
    hidden = teacher_snapshots(net, torch.tensor(ids, device=device), chosen)
    phases = policy(net.config, 2048, device)
    x = embedding_gaussian(model.embed_tokens.weight)
    nodes, weights = quadrature(device)
    rows, components, runtime = [], [], []
    if args.save_moments:
        (args.output / "moments").mkdir(exist_ok=True)
    with safe_open(args.student / "model.safetensors", framework="pt", device="cpu") as archive:
        for i, (block, (phase, multiplier)) in enumerate(zip(model.layers, phases, strict=True)):
            if args.save_moments:
                path = args.output / "moments" / f"layer_{i + 1:02d}.pt"
                temporary = path.with_suffix(".tmp")
                torch.save({"mean": x.mean.cpu(), "covariance": x.covariance.cpu()}, temporary)
                temporary.replace(path)
            if i in chosen:
                attn = block.self_attn
                span = min(2048, net.config.sliding_window) if net.config.layer_types[i] == "sliding_attention" else 2048
                block_rows, parts, replay = branch_diagnostics(net, block, hidden[i], x, archive, cfg, i,
                                                              phase / span, multiplier, args)
                rows.extend(block_rows)
                components.extend(parts)
                runtime.extend(replay)
                print(f"layer {i + 1} audited", flush=True)
            attn = block.self_attn
            mass = attention_self_mass(x, attn.q_proj.weight.float(), attn.k_proj.weight.float(),
                                       attn.q_norm.weight.float(), attn.k_norm.weight.float(),
                                       phase, multiplier, net.config.num_attention_heads)
            x, _, _ = attention_moments(x, block, mass)
            g, u, d = (p.weight.float() for p in (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj))
            moments = swiglu_moments(g, u, x, nodes, weights)
            _, x = ff_metric_and_residual(x, x, g, u, d, moments, None, block.post_feedforward_layernorm)
    save_rows(args.output / "branch_observations.csv", rows)
    save_rows(args.output / "branch_components.csv", components)
    save_rows(args.output / "branch_runtime_replay.csv", runtime)
    (args.output / "protocol.json").write_text(json.dumps({
        "teacher": str(args.teacher), "student": str(args.student), "checkpoint_mapping": sha256(args.student / "mapping.json"),
        "development": str(args.data), "data_sha256": sha256(args.data), "document_ids": cohort,
        "windows": args.windows, "layers": args.layers, "draws": args.draws, "code_sha256": sha256(__file__),
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--student", type=Path, default=Path("/tmp/dry_disutil_20261218/query_layered_frontier/cross6"))
    parser.add_argument("--data", type=Path, default=Path("data/pg19/wiki_pg19_validation.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 8, 16, 29, 32])
    parser.add_argument("--windows", type=int, nargs="+", default=[32, 128, 512, 2048])
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--documents", type=int, default=3)
    parser.add_argument("--toy-samples", type=int, default=65536)
    parser.add_argument("--toy-only", action="store_true")
    parser.add_argument("--save-moments", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    save_rows(args.output / "synthetic.csv", toy(args.device, args.toy_samples))
    if not args.toy_only:
        audit(args)


if __name__ == "__main__":
    main()
