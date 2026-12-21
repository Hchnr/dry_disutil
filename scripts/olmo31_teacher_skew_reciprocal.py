"""Transfer the signed rotational term of teacher Q/K kernels using only weights."""

import argparse
from pathlib import Path
from shutil import copy2
from time import monotonic

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.fusion_export import Weights
from drydistill.query_compact import read_weights
from scripts import eval_olmo31_fixed_late_merge as fixed
from scripts import eval_olmo31_fusion_independent_domains as states
from scripts.ifeval_run import sha, verify, write_json

REPORT = fixed.REPORT / "teacher_skew_reciprocal"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_teacher_skew_reciprocal")
LOCK, PLANES = REPORT / "protocol.json", REPORT / "planes.json"
BUNDLE = WORK / "gains.safetensors"
ROLES = ("teacher_skew", "reverse_skew")
AXES = ("q", "k")
LAYERS, HEADS, PLANES_PER_HEAD, WIDTH = 32, 32, 64, 4096
PARAMETERS = 7_298_011_136
read = states.read


def checked():
    p = read(LOCK)
    for filename, digest in p["sources"].items():
        verify(Path(filename), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    if WORK.exists():
        raise ValueError("A new workflow must precede construction artifacts")
    original = fixed.freeze_design()
    specs = states.checkpoint_sources()
    for role, model in specs.items():
        cfg = read(Path(model["path"]) / "config.json")
        if tuple(cfg[key] for key in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                                      "hidden_size")) != (LAYERS, HEADS, HEADS, WIDTH):
            raise ValueError(f"The registered full OLMo attention shape changed for {role}")
    mask = Path(original["reciprocal_mask_config"])
    files = (Path(__file__), fixed.DESIGN, mask, Path(fixed.__file__), Path("src/drydistill/fusion_export.py"),
             *(Path(spec["receipt"]) for spec in specs.values()))
    p = {
        "sources": {str(path): sha(path) for path in files}, "models": specs, "mask": str(mask),
        "selected_fraction_per_layer": 0.25, "relative_global_bf16_dose_tolerance": 0.001,
        "roles": list(ROLES), "parameters": PARAMETERS, "calibration_tokens": 0,
        "teacher_forwards": 0, "gradients": 0,
        "method": "Read Code and Math Q/K weight rows multiplied by the actual normalization gains. For each "
                  "already-active reciprocal plane, compute the skew term S=a0*b1^T-a1*b0^T and its teacher "
                  "difference. The reciprocal sign controls sinh(2s)*(a0*b1^T+a1*b0^T) exactly in real "
                  "arithmetic. Rank the current active planes by the magnitude of this projection relative "
                  "to the native Code skew norm and select each layer's first quarter, stable by plane index. "
                  "Use the sign matching the Math-minus-Code increment. Reverse the signs on the same planes "
                  "for the control and match the realized BF16 squared displacement from Code's gains. "
                  "Keep unelected gain coordinates and every other tensor from fixed fusion. No reading "
                  "task prompts, predictions, reference activations or evaluation scores in construction.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("teacher skew protocol", sha(LOCK), flush=True)
    return p


def weight_keys(layer, suffix):
    return [f"model.layers.{layer}.self_attn.{a}_{suffix}.weight" for a in AXES]


def mathematical_log_scale(layer, mask):
    # Reflect the original fixed candidate's exact prescription, before BF16.
    absent = []
    for role in ("compact_query", "compact_key"):
        gate = torch.ones(WIDTH)
        gate[mask[role][layer]["keep"]] = 0
        absent.append(gate.reshape(HEADS, 2, PLANES_PER_HEAD))
    q, k = absent
    d = (k - q) * (0.5 * np.log(2.0))
    d = 0.5 * (d - d.flip(1))
    d[:, :, :32] = 0
    return d


def dot(x, y):
    return (x * y).sum(-1)


def product_inner(x_left, x_right, y_left, y_right):
    return dot(x_left, y_left) * dot(x_right, y_right)


def relative_direction(code_q, code_k, math_q, math_k):
    """Compute the signed increment projection without materializing any outer product."""
    a, b = code_q.unbind(1)
    c, d = code_k.unbind(1)
    e, f = math_q.unbind(1)
    g, h = math_k.unbind(1)
    pp = dot(a, a) * dot(d, d)
    qq = dot(b, b) * dot(c, c)
    pq = product_inner(a, d, b, c)
    projection = (product_inner(e, h, a, d) + product_inner(e, h, b, c)
                  - product_inner(f, g, a, d) - product_inner(f, g, b, c)) - (pp - qq)
    skew_norm = (pp + qq - 2 * pq).clamp_min(0).sqrt()
    response_norm = (pp + qq + 2 * pq).clamp_min(0).sqrt()
    projected_relative = projection / (skew_norm * response_norm).clamp_min(1e-30)
    return projection, projected_relative


def gain_tensors(original, log_scale):
    return tuple((values.float() * (sign * log_scale).exp()).flatten().bfloat16()
                 for values, sign in zip(original, (1, -1), strict=True))


def capture_geometry(layer, checkpoints, mask, fraction):
    gain_keys = weight_keys(layer, "norm")
    proj_keys = weight_keys(layer, "proj")
    original = [checkpoints["code31"].tensor(key, "cpu").reshape(HEADS, 2, PLANES_PER_HEAD) for key in gain_keys]
    inherited = tuple(checkpoints["fixed_masked"].tensor(key, "cpu") for key in gain_keys)
    logs = mathematical_log_scale(layer, mask)
    if not all(torch.equal(a, b) for a, b in zip(inherited, gain_tensors(original, logs), strict=True)):
        raise ValueError(f"Anchor gains could not be reproduced in layer {layer}")
    h, plane = logs[:, 0, :].nonzero(as_tuple=True)
    active = len(h)
    if not active:
        return {"keys": gain_keys, "original": original, "logs": logs, "h": h, "plane": plane,
                "direction": torch.empty(0), "records": [], "active": 0}
    effective = {}
    for name in ("code31", "math31"):
        source = checkpoints[name]
        effective[name] = []
        for proj_key, gain_key in zip(proj_keys, gain_keys, strict=True):
            projection = source.tensor(proj_key, "cpu").reshape(HEADS, 2, PLANES_PER_HEAD, WIDTH)
            gain = source.tensor(gain_key, "cpu").reshape(HEADS, 2, PLANES_PER_HEAD)
            effective[name].append(projection[h, :, plane].double() * gain[h, :, plane].double().unsqueeze(-1))
    projection, relative = relative_direction(*effective["code31"], *effective["math31"])
    if not torch.isfinite(relative).all():
        raise ValueError("Nonfinite teacher-kernel projection")
    # Preserve original coordinates on ties, and never assign a direction to zero support.
    amount = int(np.ceil(active * fraction))
    order = [i for i in torch.argsort(relative.abs(), descending=True, stable=True).tolist() if relative[i] != 0][:amount]
    if not order:
        return {"keys": gain_keys, "original": original, "logs": logs, "h": h[:0], "plane": plane[:0],
                "direction": torch.empty(0), "records": [], "active": active}
    keep = torch.tensor(order)
    records = [{"head": int(h[i]), "plane": int(plane[i]), "native_s": float(logs[h[i], 0, plane[i]]),
                "teacher_projection": float(projection[i]), "normalized_projection": float(relative[i])}
               for i in order]
    return {"keys": gain_keys, "original": original, "logs": logs, "h": h[keep], "plane": plane[keep],
            "direction": relative[keep].sign().float(), "records": records, "active": active}


def generate(layers, scale, orientation):
    tensors, energy = {}, []
    for state in layers:
        logs, h, plane = state["logs"].clone(), state["h"], state["plane"]
        d = logs[h, 0, plane].abs() * state["direction"] * (orientation * scale)
        logs[h, 0, plane], logs[h, 1, plane] = d, -d
        gains = gain_tensors(state["original"], logs)
        tensors.update(zip(state["keys"], gains, strict=True))
        energy.append(sum(float((new.float() - old.flatten().float()).square().sum(dtype=torch.float64))
                          for new, old in zip(gains, state["original"], strict=True)))
    return tensors, energy


def match(layers, target):
    low, high = 0.0, 2.0
    best = None
    for _ in range(30):
        scale = (low + high) / 2
        tensors, dose_by_layer = generate(layers, scale, -1)
        dose = sum(dose_by_layer)
        if best is None or abs(dose - target) < abs(sum(best[2]) - target):
            best = scale, tensors, dose_by_layer
        if dose < target:
            low = scale
        else:
            high = scale
    return best


def verify_models(p):
    for spec in p["models"].values():
        for name, digest in spec["shards"].items():
            verify(Path(spec["path"]) / name, digest)


@torch.inference_mode()
def construct():
    p = checked()
    if PLANES.exists():
        result = read(PLANES)
        verify(LOCK, result["protocol_sha256"])
        verify(BUNDLE, result["bundle_sha256"])
        return
    start = monotonic()
    torch.set_num_threads(5)
    verify_models(p)
    sources = {role: Weights(spec["path"]) for role, spec in p["models"].items()}
    mask = read(Path(p["mask"]))
    layers = [capture_geometry(i, sources, mask, p["selected_fraction_per_layer"]) for i in range(LAYERS)]
    active, chosen = sum(x["active"] for x in layers), sum(len(x["h"]) for x in layers)
    if active < 300 or chosen < 75:
        raise ValueError(f"Inadequate analytic projection support: {active}, {chosen}")
    candidate, candidate_dose = generate(layers, 1.0, 1)
    scale, reverse, reverse_dose = match(layers, sum(candidate_dose))
    ratio = abs(sum(reverse_dose) / sum(candidate_dose) - 1)
    if ratio > p["relative_global_bf16_dose_tolerance"]:
        raise ValueError(f"Reverse control did not match the physical squared gain dose: {ratio}")
    inherited = {key: sources["fixed_masked"].tensor(key, "cpu") for key in candidate}
    stats = {
        "protocol_sha256": sha(LOCK), "active_planes": active, "selected_planes": chosen,
        "historical_sign_matches": sum(1 for layer in layers for row in layer["records"]
                                       if row["native_s"] * row["normalized_projection"] > 0),
        "control_scale": scale, "actual_gain_dose_from_code": dict(zip(ROLES, map(sum, (candidate_dose, reverse_dose)))),
        "global_dose_relative_gap": ratio,
        "modified_gain_elements_from_anchor": {r: sum(int((weights[k] != inherited[k]).count_nonzero())
                                                      for k in weights)
                                              for r, weights in zip(ROLES, (candidate, reverse), strict=True)},
        "layers": [{"layer": i + 1, "active_planes": layer["active"], "planes": layer["records"],
                    "candidate_gain_dose": candidate_dose[i], "control_gain_dose": reverse_dose[i]}
                   for i, layer in enumerate(layers)],
    }
    WORK.mkdir(parents=True, exist_ok=True)
    save_file({f"{role}/{k}": value for role, weights in zip(ROLES, (candidate, reverse), strict=True)
               for k, value in weights.items()}, BUNDLE)
    write_json(PLANES, stats | {"bundle_sha256": sha(BUNDLE), "seconds": monotonic() - start})
    print("teacher skew mapped", active, chosen, stats["historical_sign_matches"], scale, ratio, flush=True)


@torch.inference_mode()
def export():
    p = checked()
    stats = read(PLANES)
    verify(LOCK, stats["protocol_sha256"])
    verify(BUNDLE, stats["bundle_sha256"])
    fixed_path = Path(p["models"]["fixed_masked"]["path"])
    for name, digest in p["models"]["fixed_masked"]["shards"].items():
        verify(fixed_path / name, digest)
    known = read_weights(fixed_path)
    if len(known) != 355 or sum(v.numel() for v in known.values()) != p["parameters"]:
        raise ValueError("The fixed physical architecture changed")
    with safe_open(BUNDLE, framework="pt") as handle:
        for role in ROLES:
            receipt = REPORT / f"{role}.json"
            folder = WORK / role
            if receipt.exists():
                info = read(receipt)
                verify(PLANES, info["planes_sha256"])
                verify(folder / "model.safetensors", info["weights_sha256"])
                continue
            started = monotonic()
            changes = {key.split("/", 1)[1]: handle.get_tensor(key)
                       for key in handle.keys() if key.startswith(role + "/")}
            keys = {key for layer in range(LAYERS) for key in weight_keys(layer, "norm")}
            if set(changes) != keys or any(changes[k].shape != known[k].shape
                                           or changes[k].dtype != known[k].dtype for k in keys):
                raise ValueError("Gain bundle does not match the original tensor shapes and dtypes")
            folder.mkdir(parents=True, exist_ok=True)
            for filename in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
                             "merges.txt", "vocab.json", "special_tokens_map.json"):
                src = fixed_path / filename
                if src.is_file():
                    copy2(src, folder / filename)
            path, temporary = folder / "model.safetensors", folder / "pending.safetensors"
            save_file(known | changes, temporary, metadata={"format": "pt"})
            temporary.replace(path)
            with safe_open(path, framework="pt") as exported:
                if set(exported.keys()) != set(known):
                    raise ValueError("Exported checkpoint lost a native parameter")
                for key in exported.keys():
                    tensor = exported.get_tensor(key)
                    if not torch.equal(tensor, changes.get(key, known[key])):
                        raise ValueError(f"Incorrect physical gain write in {role}/{key}")
            cfg, tok = (sha(folder / k) for k in ("config.json", "tokenizer.json"))
            if (cfg, tok) != (p["models"]["fixed_masked"]["config_sha256"],
                               p["models"]["fixed_masked"]["tokenizer_sha256"]):
                raise ValueError("The fixed architecture or tokenizer changed")
            write_json(receipt, {"protocol_sha256": sha(LOCK), "planes_sha256": sha(PLANES),
                                 "role": role, "path": str(folder), "weights_sha256": sha(path),
                                 "parameters": p["parameters"], "tensors": len(known),
                                 "config_sha256": cfg, "tokenizer_sha256": tok,
                                 "changed_gain_elements": stats["modified_gain_elements_from_anchor"][role],
                                 "seconds": monotonic() - started})
            print("teacher skew checkpoint", role, sha(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "construct", "export"))
    args = parser.parse_args()
    {"freeze": freeze, "construct": construct, "export": export}[args.phase]()
