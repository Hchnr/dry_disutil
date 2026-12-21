"""Project the full teacher attention kernel onto earlier reciprocal RoPE actions."""

import argparse
import fcntl
from pathlib import Path
from shutil import copy2
from time import monotonic

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_sliding_rotary_config
from drydistill.query_compact import read_weights
from scripts import olmo31_teacher_skew_reciprocal as parent
from scripts.ifeval_run import sha, verify, write_json

REPORT = parent.REPORT / "lag_projected_skew"
WORK = parent.WORK / "lag_projected_skew"
LOCK, STATS = REPORT / "protocol.json", REPORT / "geometry.json"
BUNDLE = WORK / "gains.safetensors"
ROLES = ("short_lag", "long_lag")
SHORT, LONG = (16, 256), (512, 1024)
READ = parent.read


def checked():
    p = READ(LOCK)
    for path, digest in p["sources"].items():
        verify(Path(path), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    prior = parent.checked()
    geometry = READ(parent.PLANES)
    verify(parent.LOCK, geometry["protocol_sha256"])
    if WORK.exists():
        raise ValueError("The lag evaluation must freeze before construction artifacts")
    parent_cfg = Path(prior["models"]["code31"]["path"]) / "config.json"
    p = {
        "sources": {str(path): sha(path) for path in (Path(__file__), parent.LOCK, parent.PLANES,
                   parent_cfg, Path(parent.__file__), Path("src/drydistill/olmo_rope.py"))},
        "models": prior["models"], "mask": prior["mask"], "parameters": parent.PARAMETERS,
        "roles": list(ROLES), "short_distance_inclusive": list(SHORT), "long_distance_inclusive": list(LONG),
        "budget_per_layer": [len(r["planes"]) for r in geometry["layers"]],
        "maximum_bf16_global_dose_gap": prior["relative_global_bf16_dose_tolerance"],
        "minimum_role_direction_disagreements": 24,
        "method": "Full-head attention-kernel projection. Factor Math-minus-Code score kernels by the "
                  "difference in effective Q and K rows. Integrate their projection onto each active "
                  "Code reciprocal derivative over a band of positive causal distances. Include both "
                  "teacher diagonal and cross terms and their interference across frequencies. "
                  "Prioritize the short-band normalized projection using the same number of support "
                  "planes per layer as the earlier method. The control uses long-band signs on the "
                  "same selected support and matches actual total BF16 gain dose. Keep the native "
                  "physical tensors, rotary tables, context and prompt behavior unchanged outside gains. "
                  "No token inputs, generated samples, teacher forwards, or backpropagation during construction.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("lag-directed map frozen", sha(LOCK), sum(p["budget_per_layer"]), flush=True)
    return p


def gram_rows(left, right):
    # [head, component, plane, feature] -> [head, component, plane, component, plane]
    h, c, f, k = left.shape
    return (left.reshape(h, c * f, k) @ right.reshape(h, c * f, k).transpose(-2, -1)).reshape(h, c, f, c, f)


def cross_projection(q_baseline, k_baseline, q_target, k_target):
    """Project each teacher diagonal/skew term onto every reciprocal derivative."""
    q, k = gram_rows(q_baseline, q_target), gram_rows(k_baseline, k_target)

    def one(axis_q, axis_k):
        return q[:, 0, :, axis_q, :] * k[:, 1, :, axis_k, :] + q[:, 1, :, axis_q, :] * k[:, 0, :, axis_k, :]

    return one(0, 0) + one(1, 1), one(0, 1) - one(1, 0)


def score(diagonal, skew, inv, bounds, derivative_norm):
    pos = torch.arange(bounds[0], bounds[1] + 1, device=inv.device, dtype=inv.dtype)
    angles = pos[:, None] * inv[None, :]
    sin, cos = angles.sin(), angles.cos()
    a = sin.T @ cos / len(pos)
    b = sin.T @ sin / len(pos)
    # A bounded denominator keeps phases with negligible native response out of the tail of the ranking.
    active_response = b.diag().clamp_min(1e-20).sqrt() * derivative_norm
    floor = active_response.median(dim=1, keepdim=True).values * 0.03125
    residual = (diagonal * a + skew * b).sum(-1)
    return residual / torch.maximum(active_response, floor).clamp_min(1e-20)


def effective_projection(model, layer, gains, device):
    weighted = []
    for key, gain in zip(parent.weight_keys(layer, "proj"), gains, strict=True):
        weight = model.tensor(key, device).float().reshape(parent.HEADS, 2, parent.PLANES_PER_HEAD, parent.WIDTH)
        weighted.append(weight * gain.to(device).float().unsqueeze(-1))
    return weighted


def derivative_norm(q, k):
    a, b = q.unbind(1)
    c, d = k.unbind(1)
    return (parent.dot(a, a) * parent.dot(d, d) + parent.dot(b, b) * parent.dot(c, c)
            + 2 * parent.dot(a, b) * parent.dot(d, c)).clamp_min(0).sqrt()


def layer_geometry(p, layer, sources, mask, rotary, layer_types, device):
    keys = parent.weight_keys(layer, "norm")
    shape = (parent.HEADS, 2, parent.PLANES_PER_HEAD)
    base, spec = (sources[role] for role in ("code31", "math31"))
    base_gains = [base.tensor(k, "cpu").reshape(shape) for k in keys]
    math_gains = [spec.tensor(k, "cpu").reshape(shape) for k in keys]
    inherited = [sources["fixed_masked"].tensor(k, "cpu") for k in keys]
    native = parent.mathematical_log_scale(layer, mask)
    if not all(torch.equal(a, b) for a, b in zip(inherited, parent.gain_tensors(base_gains, native), strict=True)):
        raise ValueError(f"The original reciprocal transform changed at layer {layer}")
    cq, ck = effective_projection(base, layer, base_gains, device)
    mq, mk = effective_projection(spec, layer, math_gains, device)
    first_d, first_s = cross_projection(cq, ck, mq - cq, mk)
    second_d, second_s = cross_projection(cq, ck, cq, mk - ck)
    norm = derivative_norm(cq, ck)
    short, long = [score(first_d + second_d, first_s + second_s, rotary[layer_types[layer]], bounds, norm).cpu()
                   for bounds in (p["short_distance_inclusive"], p["long_distance_inclusive"])]
    if not torch.isfinite(short).all() or not torch.isfinite(long).all():
        raise ValueError(f"Nonfinite full-kernel directional projection in layer {layer}")
    active = native[:, 0].nonzero(as_tuple=False)
    h, plane = active.unbind(-1)
    count = p["budget_per_layer"][layer]
    indices = torch.argsort(short[h, plane].abs(), descending=True, stable=True)[:count]
    h, plane = h[indices], plane[indices]
    short_order, long_order = short[h, plane].sign(), long[h, plane].sign()
    if len(h) != count or torch.any(short_order == 0) or torch.any(long_order == 0):
        raise ValueError("Short/long matched support has insufficient analytic leverage")
    states = {"keys": keys, "original": base_gains, "logs": native, "h": h, "plane": plane}
    records = [{"layer": layer + 1, "head": int(h[j]), "plane": int(plane[j]),
                "short_signed": float(short[h[j], plane[j]]), "long_signed": float(long[h[j], plane[j]]),
                "historical_signed_scale": float(native[h[j], 0, plane[j]])} for j in range(count)]
    return states | {"direction": short_order}, states | {"direction": -long_order}, records


@torch.inference_mode()
def fit(gpu):
    p = checked()
    if STATS.exists():
        data = READ(STATS)
        verify(LOCK, data["protocol_sha256"])
        verify(BUNDLE, data["bundle_sha256"])
        return
    parent.verify_models(p)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(gpu)
    device = f"cuda:{gpu}"
    sources = {key: Weights(spec["path"]) for key, spec in p["models"].items()}
    cfg = AutoConfig.from_pretrained(sources["code31"].path, local_files_only=True)
    local = olmo_sliding_rotary_config(cfg)
    if local is None:
        raise ValueError("Checkpoint no longer requires the known sliding/full rotary policy")
    rotary = {key: Olmo3RotaryEmbedding(config, device=device).inv_freq
              for key, config in (("sliding_attention", local), ("full_attention", cfg))}
    mask = READ(Path(p["mask"]))
    started = monotonic()
    measurements = [layer_geometry(p, i, sources, mask, rotary, cfg.layer_types, device)
                    for i in range(parent.LAYERS)]
    short, long, raw = zip(*measurements, strict=True)
    rows = [row for layer in raw for row in layer]
    opposed = sum(row["short_signed"] * row["long_signed"] < 0 for row in rows)
    known = {(x["layer"], z["head"], z["plane"]) for x in READ(parent.PLANES)["layers"] for z in x["planes"]}
    common = sum((r["layer"], r["head"], r["plane"]) in known for r in rows)
    stats = {"protocol_sha256": sha(LOCK), "planes": rows, "selected": len(rows), "opposed": opposed,
             "support_overlap_with_per_plane_reference": common, "seconds": monotonic() - started}
    if opposed < p["minimum_role_direction_disagreements"]:
        write_json(STATS, stats | {"qualified": False})
        print("insufficient short/long direction separation", opposed, len(rows), common, flush=True)
        return
    primary, a = parent.generate(short, 1.0, 1)
    scale, comparator, b = parent.match(long, sum(a))
    gap = abs(sum(a) / sum(b) - 1)
    if gap > p["maximum_bf16_global_dose_gap"]:
        raise ValueError(f"Unmatched long-lag BF16 control: {gap}")
    WORK.mkdir(parents=True, exist_ok=True)
    save_file({f"{role}/{k}": v for role, values in zip(ROLES, (primary, comparator), strict=True)
               for k, v in values.items()}, BUNDLE)
    write_json(STATS, stats | {"qualified": True, "short_dose": a, "long_dose": b, "control_scale": scale,
                              "dose_gap": gap, "bundle_sha256": sha(BUNDLE)})
    print("lag-projected geometry", len(rows), opposed, common, gap, flush=True)


@torch.inference_mode()
def export():
    p, stats = checked(), READ(STATS)
    verify(LOCK, stats["protocol_sha256"])
    if not stats["qualified"]:
        raise ValueError("The short/long separation gate did not authorize a checkpoint export")
    verify(BUNDLE, stats["bundle_sha256"])
    m = p["models"]["fixed_masked"]
    directory = Path(m["path"])
    for file, digest in m["shards"].items():
        verify(directory / file, digest)
    source = read_weights(directory)
    count = sum(x.numel() for x in source.values())
    if count != p["parameters"] or len(source) != 355:
        raise ValueError("The unchanged original fixed fusion shape changed")
    info = READ(Path(m["receipt"]))
    with safe_open(BUNDLE, framework="pt") as tensors:
        for role in ROLES:
            receipt = REPORT / f"{role}.json"
            model = WORK / role
            if receipt.exists():
                verify(STATS, READ(receipt)["geometry_sha256"])
                verify(model / "model.safetensors", READ(receipt)["weights_sha256"])
                continue
            started = monotonic()
            subset = {key.split("/", 1)[1]: tensors.get_tensor(key)
                      for key in tensors.keys() if key.startswith(role + "/")}
            expected = {key for i in range(parent.LAYERS) for key in parent.weight_keys(i, "norm")}
            if set(subset) != expected or any(subset[key].shape != source[key].shape
                                             or subset[key].dtype != source[key].dtype for key in expected):
                raise ValueError("Unexpected changed tensor shapes or dtypes")
            changed = sum(int((source[k] != v).count_nonzero()) for k, v in subset.items())
            model.mkdir(parents=True, exist_ok=True)
            for filename in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
                             "merges.txt", "vocab.json", "special_tokens_map.json"):
                src = directory / filename
                if src.is_file():
                    copy2(src, model / filename)
            temporary = model / "pending.safetensors"
            path = model / "model.safetensors"
            save_file(source | subset, temporary, metadata={"format": "pt"})
            temporary.replace(path)
            with safe_open(path, framework="pt") as out:
                if set(out.keys()) != set(source):
                    raise ValueError("An original tensor was lost")
                for key in out.keys():
                    if not torch.equal(out.get_tensor(key), subset.get(key, source[key])):
                        raise ValueError(f"Physical output validation failed for {role}/{key}")
            for name in ("config", "tokenizer"):
                verify(model / f"{name}.json", info[f"{name}_sha256"])
            write_json(receipt, {"protocol_sha256": sha(LOCK), "geometry_sha256": sha(STATS),
                                 "role": role, "path": str(model), "weights_sha256": sha(path),
                                 "parameters": count, "tensors": len(source), "changed_gain_elements": changed,
                                 "seconds": monotonic() - started})
            print(role, "native-lag physical checkpoint", sha(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "export"))
    parser.add_argument("device", type=int, nargs="?")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "export":
        export()
    elif args.device is None:
        parser.error("fit requires a CUDA device")
    else:
        with Path(f"/tmp/dry_disutil_20261218/cuda{args.device}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(args.device)
