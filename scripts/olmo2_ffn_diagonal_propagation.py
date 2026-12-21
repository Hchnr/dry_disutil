"""Construct an OLMo 2 FFN student with only residual marginal moments."""

import argparse
import gc
import json
import statistics
import time
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import torch
from olmo2_ffn_gaussian_fold import apply_layer
from olmo2_plane_validation import load_checkpoint
from query_layered_frontier import write_student
from report_query_frontier import save

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import (
    SwiGLUMoments,
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    quadrature,
    swiglu_moments,
)


@dataclass
class Marginals:
    mean: torch.Tensor
    variance: torch.Tensor

    def rms_gain(self, norm):
        energy = self.mean.square().mean() + self.variance.mean() + norm.variance_epsilon
        return norm.weight.float() * energy.rsqrt()


def embedding_marginals(weight, chunk):
    mean = weight.mean(0, dtype=torch.float32)
    variance = torch.zeros_like(mean)
    for rows in weight.split(chunk):
        variance += (rows.float() - mean).square().sum(0)
    return Marginals(mean, variance / len(weight))


def attention_marginals(inputs, layer, self_mass, other_tokens):
    attn = layer.self_attn
    transform = attn.o_proj.weight.float() @ attn.v_proj.weight.float()
    mean = transform @ inputs.mean
    mix = self_mass**2 + (1 - self_mass)**2 / other_tokens
    variance = mix * (transform.square() @ inputs.variance)
    gain = Marginals(mean, variance).rms_gain(layer.post_attention_layernorm)
    cross = self_mass * transform.diagonal() * inputs.variance * gain
    residual_var = inputs.variance + variance * gain.square() + 2 * cross
    return Marginals(inputs.mean + mean * gain, residual_var.clamp_min(0))


def swiglu_marginals(gate, up, inputs, nodes, weights):
    gate_var = (gate.square() @ inputs.variance).clamp_min(0)
    up_var = (up.square() @ inputs.variance).clamp_min(0)
    gate_up = (gate * up) @ inputs.variance
    gate_std = gate_var.clamp_min(1e-20).sqrt()
    gate_at_nodes = (gate @ inputs.mean)[:, None] + gate_std[:, None] * nodes
    up_along_gate = gate_up / gate_std
    up_mean = (up @ inputs.mean)[:, None] + up_along_gate[:, None] * nodes
    up_cond_var = (up_var - up_along_gate.square()).clamp_min(0)
    sigmoid = gate_at_nodes.sigmoid()
    silu = gate_at_nodes * sigmoid
    silu_grad = sigmoid + silu * (1 - sigmoid)
    eg = (silu_grad * up_mean) @ weights
    eu = silu @ weights
    explained = eg.square() * gate_var + eu.square() * up_var + 2 * eg * eu * gate_up
    return SwiGLUMoments(
        mean=(silu * up_mean) @ weights,
        second=(silu.square() * (up_mean.square() + up_cond_var[:, None])) @ weights,
        gate_gradient=eg,
        up_gradient=eu,
        explained_variance=explained,
    )


def ffn_marginals(inputs, gate, up, down, moments, norm):
    channel_linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    channel_variance = (moments.second - moments.mean.square()).clamp_min(0)
    innovation = (channel_variance - moments.explained_variance).clamp_min(0)
    down_square = down.square()
    linear = down @ channel_linear
    mean = down @ moments.mean
    variance = linear.square() @ inputs.variance + down_square @ innovation
    gain = Marginals(mean, variance).rms_gain(norm)
    gain_square = gain.square()
    energy = mean.square().sum() + variance.sum() + len(mean) * norm.variance_epsilon
    radial = mean / energy.clamp_min(1e-20)
    projection = mean @ down
    metric = (down_square.T @ gain_square
              - 2 * projection * ((radial * gain_square) @ down)
              + projection.square() * (radial.square() @ gain_square))
    cross = linear.diagonal() * inputs.variance * gain
    residual_var = inputs.variance + variance * gain_square + 2 * cross
    return metric.clamp_min(0), Marginals(inputs.mean + mean * gain, residual_var.clamp_min(0))


def study(path):
    plan = json.loads(path.read_text())
    for file, expected in plan["sources"].items():
        if sha256(file) != expected:
            raise ValueError(f"Changed frozen input: {file}")
    reference = Path(plan["reference_study"])
    if sha256(reference) != plan["reference_study_sha256"]:
        raise ValueError("Changed matched full-covariance reference")
    return plan


def teacher_model(plan, device):
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    model = load_checkpoint(Path(plan["teacher"]), device)
    cfg = model.config
    if (cfg.model_type != "olmo2" or cfg.hidden_act != "silu"
        or cfg.num_attention_heads != cfg.num_key_value_heads
        or cfg.intermediate_size - plan["removed_per_layer"] != plan["width"]):
        raise ValueError("Expected the frozen matched-head SwiGLU OLMo 2 model")
    return model


def measure_masks(model, plan, device, diagonal):
    """Time only ranking, with the teacher already loaded on the same GPU."""
    rules = quadrature(device, order=plan["marginal_order"])
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    resident = torch.cuda.memory_allocated(device)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    wall_start = time.perf_counter()
    start.record()
    embedding = embedding_marginals if diagonal else embedding_gaussian
    residual = embedding(model.model.embed_tokens.weight, chunk=plan["profile"]["embedding_chunk"])
    masks, traces, finite = [], [], []
    for layer in model.model.layers:
        mix = plan["attention_self_mass"]
        neighbors = plan["attention_neighbors"]
        gate, up, down = (p.weight.float() for p in
                          (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        if diagonal:
            inputs = attention_marginals(residual, layer, mix, neighbors)
            moments = swiglu_marginals(gate, up, inputs, *rules)
            metric, residual = ffn_marginals(inputs, gate, up, down, moments, layer.post_feedforward_layernorm)
            variance = residual.variance
        else:
            inputs = add_attention(residual, layer, True, self_mass=mix, other_tokens=neighbors)
            moments = swiglu_moments(gate, up, inputs, *rules)
            metric, residual = ff_metric_and_residual(inputs, inputs, gate, up, down, moments, None,
                                                      layer.post_feedforward_layernorm)
            variance = residual.covariance.diagonal()
        importance = (moments.second * metric).clamp_min(0)
        masks.append(importance.argsort(stable=True)[:plan["removed_per_layer"]])
        traces.append(torch.stack((residual.mean, variance)))
        finite.append(torch.isfinite(importance).all() & torch.isfinite(traces[-1]).all())
    end.record()
    end.synchronize()
    wall = time.perf_counter() - wall_start
    peak = torch.cuda.max_memory_allocated(device)
    if not torch.stack(finite).all().item():
        raise FloatingPointError("Nonfinite marginal moment or ranking")
    return torch.stack(masks).cpu().tolist(), torch.stack(traces).cpu(), {
        "cuda_ms": start.elapsed_time(end), "wall_seconds": wall, "peak_allocated_bytes": peak,
        "resident_allocated_bytes": resident, "incremental_peak_bytes": peak - resident,
    }


@torch.inference_mode()
def export(path, device):
    plan = study(path)
    teacher, base, target = (Path(plan[key]) for key in ("teacher", "base", "candidate"))
    if target.exists():
        raise ValueError(f"Use a fresh output directory: {target}")
    started = time.perf_counter()
    base_map = json.loads((base / "mapping.json").read_text())
    with (base / "model.safetensors").open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != base_map["model_sha256"]:
            raise ValueError("Changed starting checkpoint")
    verified = time.perf_counter()
    model = teacher_model(plan, device)
    torch.cuda.synchronize(device)
    loaded = time.perf_counter()
    masks, _, timing = measure_masks(model, plan, device, diagonal=True)
    ranked = time.perf_counter()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    config = json.loads((base / "config.json").read_text())
    config["intermediate_size"] = plan["width"]
    state = read_weights(base)
    for i, removed in enumerate(masks):
        apply_layer(state, i, {"removed": removed, "folds": []})
    count = sum(weight.numel() for weight in state.values())
    if count != plan["parameters"]:
        raise ValueError("Unexpected physical parameter count")
    sliced = time.perf_counter()
    digest = write_student(state, config, base, target)
    seconds = time.perf_counter()
    dump(target / "mapping.json", {
        "mode": "bounded_axes_ffn_diagonal_propagation", "teacher": str(teacher), "base": str(base),
        "parameters": count, "original_parameters": plan["teacher_parameters"],
        "plan_sha256": sha256(path), "base_model_sha256": base_map["model_sha256"], "model_sha256": digest,
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "peak_allocated_bytes": timing["peak_allocated_bytes"], "construction_seconds": seconds - started,
        "phases": {"verify_base_seconds": verified - started, "load_teacher_seconds": loaded - verified,
                   "rank_seconds": ranked - loaded, "read_slice_seconds": sliced - ranked,
                   "write_hash_seconds": seconds - sliced, "ranking": timing},
        "layers": [{"layer": i + 1, "removed": ids} for i, ids in enumerate(masks)],
    })
    print(f"{target.name}: {count} parameters, sha256={digest}; ranking {timing['cuda_ms']:.1f} ms", flush=True)


@torch.inference_mode()
def profile(path, device):
    plan = study(path)
    model = teacher_model(plan, device)
    settings = plan["profile"]
    values = {"full": [], "diagonal": []}
    traces, masks = {}, {}
    for i in range(settings["warmup_per_method"] + settings["matched_repeats"]):
        modes = ["full", "diagonal"] if i % 2 == 0 else ["diagonal", "full"]
        for method in modes:
            masks[method], traces[method], timing = measure_masks(model, plan, device, diagonal=method == "diagonal")
            if i >= settings["warmup_per_method"]:
                values[method].append({"round": i, "order": modes.index(method), **timing})
                print(f"{method} round={i}: {timing['cuda_ms']:.1f} ms", flush=True)
    reference_plan = json.loads(Path(plan["reference_study"]).read_text())
    original = json.loads((Path(reference_plan["candidate"]) / "mapping.json").read_text())
    candidate = json.loads((Path(plan["candidate"]) / "mapping.json").read_text())
    layer_analysis = []
    for i, (full, reference, diagonal, physical) in enumerate(zip(
        masks["full"], original["layers"], masks["diagonal"], candidate["layers"], strict=True
    )):
        if set(full) != set(reference["removed"]) or set(diagonal) != set(physical["removed"]):
            raise ValueError(f"Matched ranking failed to reproduce frozen masks at layer {i + 1}")
        f, d = (traces[name][i] for name in ("full", "diagonal"))
        error = (f - d).norm(dim=1) / f.norm(dim=1).clamp_min(1e-20)
        layer_analysis.append({"layer": i + 1, "removed_per_model": len(full),
                               "shared_removed": len(set(full) & set(diagonal)),
                               "residual_mean_relative_l2": float(error[0]),
                               "residual_variance_relative_l2": float(error[1])})
    fields = ("cuda_ms", "wall_seconds", "resident_allocated_bytes", "incremental_peak_bytes", "peak_allocated_bytes")
    medians = {method: {key: statistics.median(row[key] for row in rows) for key in fields}
               for method, rows in values.items()}
    ratios = [full["cuda_ms"] / diag["cuda_ms"] for full, diag in zip(values["full"], values["diagonal"], strict=True)]
    dump(path.parent / "profile.json", {"gpu": torch.cuda.get_device_name(device), "device": device,
         "scope": "Resident teacher, embeddings, residual propagation and mask ranking, both without folding",
         "plan_sha256": sha256(path), "settings": settings, "observations": values,
         "median": medians, "paired_cuda_speedup": ratios})
    save(path.parent / "layer_comparison.csv", layer_analysis)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("step", choices=("export", "profile"))
    args = parser.parse_args()
    (export if args.step == "export" else profile)(args.plan, args.device)
