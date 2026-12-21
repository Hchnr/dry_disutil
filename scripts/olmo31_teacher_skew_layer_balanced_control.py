"""Build a physical reversed teacher-skew control matched in realized BF16 dose by layer."""

import argparse
from fractions import Fraction
from math import exp, inf, nextafter
from pathlib import Path
from shutil import copy2
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.fusion_export import Weights
from scripts import olmo31_teacher_skew_reciprocal as origin
from scripts.ifeval_run import sha, verify, write_json

ROLE = "sensitivity_control"
REPORT = origin.REPORT / ROLE
LOCK, DOSES, RECEIPT = (REPORT / k for k in ("construction_protocol.json", "doses.json", "checkpoint.json"))
WORK = origin.WORK / ROLE
SHARD, BUNDLE = WORK / "model.safetensors", WORK / "balanced_gains.safetensors"
SIDECARS = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt",
            "vocab.json", "special_tokens_map.json")
TOLERANCE = Fraction(1, 100)
READ = origin.read


def freeze():
    original = origin.checked()
    planes = READ(origin.PLANES)
    verify(origin.LOCK, planes["protocol_sha256"])
    verify(origin.BUNDLE, planes["bundle_sha256"])
    if planes["selected_planes"] != 275 or len(planes["layers"]) != origin.LAYERS:
        raise ValueError("The original selected 275 planes changed")
    models = {r: original["models"][r] for r in ("code31", "fixed_masked")}
    for r in origin.ROLES:
        receipt = origin.REPORT / f"{r}.json"
        physical = READ(receipt)
        verify(origin.LOCK, physical["protocol_sha256"])
        verify(origin.PLANES, physical["planes_sha256"])
        models[r] = {"path": physical["path"], "receipt": str(receipt),
                     "shards": {"model.safetensors": physical["weights_sha256"]}}
    fixed = Path(models["fixed_masked"]["path"])
    files = [Path(__file__), origin.LOCK, origin.PLANES, origin.BUNDLE, Path(origin.__file__),
             *(Path(s["receipt"]) for s in models.values()), *(fixed / name for name in SIDECARS)]
    plan = {"sources": {str(f): sha(f) for f in files}, "models": models, "role": ROLE,
            "parameters": origin.PARAMETERS, "planes": 275, "max_relative_layer_dose_gap": float(TOLERANCE),
            "calibration_tokens": 0, "teacher_forwards": 0, "gradients": 0,
            "method": "Freeze the existing selected planes and flip the signed teacher direction. For each plane, "
                      "round the actual Code gains times the reciprocal positive-amplitude factors to native BF16. "
                      "Find the neighboring realized BF16 gain levels bracketing the directed checkpoint's actual four-"
                      "gain squared displacement from Code, using adjacent binary64 amplitudes (or one exact dose). "
                      "Exactly enumerate upper-level subsets over sorted (head, plane) within each layer, minimizing "
                      "the sum of raised dyadic doses' distance to the directed selected-coordinate total. Use the "
                      "lowest lexical bitmask on ties. Inherited fixed gains contribute identically to both layer doses. "
                      "No other gain coordinates or weights change. Maximum permitted layer-wide relative deviation "
                      "is 1%; compare the actual exported BF16 gains bitwise. Construction reads no evaluation outputs."}
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("The layer-balance construction protocol changed after freeze")
    if not LOCK.exists():
        if WORK.exists() or DOSES.exists() or RECEIPT.exists():
            raise ValueError("New artifacts exist before locking layer matching")
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json(LOCK, plan)
    return plan, planes


def energy(base, other):
    return sum((Fraction(float(a)) - Fraction(float(b))) ** 2 for a, b in zip(base, other, strict=True))


def bracket(base, target, reverse_sign):
    pattern = (reverse_sign, -reverse_sign, -reverse_sign, reverse_sign)

    def sample(amplitude):
        x = torch.tensor([float(b) * exp(z * amplitude) for b, z in zip(base, pattern, strict=True)],
                         dtype=torch.float64).bfloat16()
        return amplitude, x, energy(base, x)

    low, high = sample(0.0), sample(1.0)
    if target <= 0 or high[2] < target:
        raise ValueError("Directed dose does not fit the locked nondegenerate amplitude bracket")
    while nextafter(low[0], inf) < high[0]:
        mid = sample((low[0] + high[0]) / 2)
        if mid[2] == target:
            return mid, mid
        if mid[2] < target:
            low = mid
        else:
            high = mid
    if not (0 < low[0] and low[2] < target <= high[2]):
        raise ValueError("The selected reverse levels are not adjacent and on the correct signed branch")
    return low, high


def best_subset(increments, required):
    denominator = max(x.denominator for x in (required, *increments))
    if denominator & (denominator - 1):
        raise ValueError("Only exact dyadic BF16 doses can enter the subset search")
    target = int(required * denominator)
    choices = [0]
    for value in increments:
        step = int(value * denominator)
        choices.extend([x + step for x in choices])
    return min(range(len(choices)), key=lambda i: (abs(choices[i] - target), i))


def view(layer, readers):
    keys = origin.weight_keys(layer, "norm")
    return keys, {r: torch.stack([source.tensor(k, "cpu") for k in keys]).reshape(2, origin.HEADS, 2, origin.PLANES_PER_HEAD)
                  for r, source in readers.items()}


def squared_dose(code, weights):
    return float((weights.double() - code.double()).square().sum())


def actual_direction(code, weights, sign):
    direction = torch.tensor(([sign, -sign], [-sign, sign]))
    relative = (weights.double() - code.double()) * code.double().sign() * direction
    return bool((relative >= 0).all() and (relative > 0).any())


def layer_match(layer, record, sources):
    keys, cases = view(layer, sources)
    code, fixed = cases["code31"], cases["fixed_masked"]
    target, old = (cases[r] for r in origin.ROLES)
    if any(t.dtype != torch.bfloat16 for t in cases.values()):
        raise ValueError(f"All gains must be physically BF16: layer {layer + 1}")
    inherited = torch.ones_like(fixed, dtype=torch.bool)
    choices, new = [], fixed.clone()
    coordinates = set()
    for row in sorted(record["planes"], key=lambda x: (x["head"], x["plane"])):
        h, p = row["head"], row["plane"]
        if (h, p) in coordinates or row["normalized_projection"] == 0:
            raise ValueError(f"Duplicate or directionless plane: {layer}/{h}/{p}")
        coordinates.add((h, p))
        inherited[:, h, :, p] = False
        base, original, reverse = (v[:, h, :, p].flatten() for v in (code, target, old))
        direction = 1 if row["normalized_projection"] > 0 else -1
        if not (actual_direction(base.reshape(2, 2), original.reshape(2, 2), direction)
                and actual_direction(base.reshape(2, 2), reverse.reshape(2, 2), -direction)):
            raise ValueError(f"Original gain orientation changed: {layer}/{h}/{p}")
        dose = energy(base, original)
        low, high = bracket(base, dose, -direction)
        choices.append((h, p, direction, base, dose, low, high))
    if any(not torch.equal(v[inherited].view(torch.int16), fixed[inherited].view(torch.int16)) for v in (target, old)):
        raise ValueError(f"Original checkpoints disagree off the locked support: {layer + 1}")
    increments = [high[2] - low[2] for *_, low, high in choices]
    required = sum((dose - low[2] for *_, dose, low, high in choices), Fraction(0))
    mask = best_subset(increments, required)
    records, selected_target, selected_new = [], Fraction(0), Fraction(0)
    for i, (h, p, direction, base, dose, low, high) in enumerate(choices):
        use_high = bool(mask & (1 << i))
        amplitude, value, realized = high if use_high else low
        if not actual_direction(base.reshape(2, 2), value.reshape(2, 2), -direction):
            raise ValueError(f"Rebalanced checkpoint left the reverse branch: {layer}/{h}/{p}")
        new[:, h, :, p] = value.reshape(2, 2)
        selected_target += dose
        selected_new += realized
        records.append({"head": h, "plane": p, "reverse_sign": -direction, "target_dose": float(dose),
                        "lower": [low[0], float(low[2])], "upper": [high[0], float(high[2])],
                        "used_upper": use_high, "physical_bf16_gain_bits": value.view(torch.int16).tolist()})
    original_dose, old_dose, balanced_dose = (squared_dose(code, x) for x in (target, old, new))
    for exact, stored in ((original_dose, record["candidate_gain_dose"]), (old_dose, record["control_gain_dose"])):
        if abs(exact - stored) > 1e-10:
            raise ValueError(f"Historical dose disagrees with the physical source: {layer + 1}")
    return dict(zip(keys, [t.flatten() for t in new], strict=True)), {
        "layer": layer + 1, "planes": records, "subset_mask": mask,
        "directed_total": original_dose, "original_reversed_total": old_dose, "balanced_reversed_total": balanced_dose,
        "directed_selected": float(selected_target), "balanced_reversed_selected": float(selected_new),
        "relative_total_gap": abs(balanced_dose - original_dose) / original_dose,
        "relative_selected_gap": float(abs(selected_new - selected_target) / selected_target) if selected_target else 0.0,
        "old_relative_total_gap": abs(old_dose - original_dose) / original_dose,
        "gain_sites_changed_from_anchor": int((new.view(torch.int16) != fixed.view(torch.int16)).sum()),
    }


def construct():
    plan, planes = freeze()
    if DOSES.exists():
        d = READ(DOSES)
        verify(LOCK, d["protocol_sha256"])
        if d["passed_layer_dose_gate"]:
            verify(BUNDLE, d["gain_bundle_sha256"])
        return d
    for model in plan["models"].values():
        for f, digest in model["shards"].items():
            verify(Path(model["path"]) / f, digest)
    started = monotonic()
    readers = {role: Weights(s["path"]) for role, s in plan["models"].items()}
    gains, rows = {}, []
    for i, layer in enumerate(planes["layers"]):
        g, row = layer_match(i, layer, readers)
        gains.update(g)
        rows.append(row)
    if sum(len(r["planes"]) for r in rows) != plan["planes"]:
        raise ValueError("Realized gain support does not contain the locked 275 planes")
    totals = {f: sum(x[f] for x in rows) for f in ("directed_total", "original_reversed_total", "balanced_reversed_total")}
    worst = max(x["relative_total_gap"] for x in rows)
    passed = worst <= plan["max_relative_layer_dose_gap"]
    info = {"protocol_sha256": sha(LOCK), "layers": rows, "total_doses": totals, "passed_layer_dose_gate": passed,
            "max_relative_layer_dose_gap": worst, "max_relative_layer_selected_dose_gap": max(r["relative_selected_gap"] for r in rows),
            "old_max_relative_layer_dose_gap": max(r["old_relative_total_gap"] for r in rows),
            "gain_sites_changed_from_anchor": sum(r["gain_sites_changed_from_anchor"] for r in rows),
            "elapsed_match_seconds_after_verified_sources": monotonic() - started}
    if passed:
        WORK.mkdir(parents=True, exist_ok=True)
        save_file(gains, BUNDLE)
        info["gain_bundle_sha256"] = sha(BUNDLE)
    write_json(DOSES, info)
    print("layer matched", worst, passed, totals, sha(DOSES), flush=True)
    return info


@torch.inference_mode()
def export():
    start = monotonic()
    d = construct()
    if not d["passed_layer_dose_gate"]:
        return
    if RECEIPT.exists():
        verify(SHARD, READ(RECEIPT)["weights_sha256"])
        return
    p = READ(LOCK)
    catalog = p["models"]["fixed_masked"]
    fixed = Path(catalog["path"])
    for name, digest in catalog["shards"].items():
        verify(fixed / name, digest)
    for name in SIDECARS:
        copy2(fixed / name, WORK / name)
        verify(WORK / name, p["sources"][str(fixed / name)])
    source_path = fixed / "model.safetensors"
    with safe_open(source_path, framework="pt") as source, safe_open(BUNDLE, framework="pt") as by_layer:
        gains = {k: by_layer.get_tensor(k) for k in by_layer.keys()}
        if len(gains) != 2 * origin.LAYERS or not set(gains).issubset(source.keys()):
            raise ValueError("Unexpected changed gain tensor inventory")
        total = {k: gains[k] if k in gains else source.get_tensor(k) for k in source.keys()}
        pending = WORK / "pending.safetensors"
        save_file(total, pending, metadata={"format": "pt"})
        pending.replace(SHARD)
        del total
        count, bits = 0, 0
        with safe_open(SHARD, framework="pt") as destination:
            if set(source.keys()) != set(destination.keys()) or len(destination.keys()) != 355:
                raise ValueError("Physical tensor inventory differs from the anchor")
            for key in destination.keys():
                a, b = destination.get_tensor(key), gains[key] if key in gains else source.get_tensor(key)
                if b.shape != a.shape or b.dtype != a.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(f"Bitwise physical export verification failed: {key}")
                count += a.numel()
                if key in gains:
                    bits += int((a.view(torch.int16) != source.get_tensor(key).view(torch.int16)).sum())
    if count != p["parameters"] or bits != d["gain_sites_changed_from_anchor"]:
        raise ValueError("Changed bit count or parameter budget was not reproduced")
    write_json(RECEIPT, {"protocol_sha256": sha(LOCK), "doses_sha256": sha(DOSES), "role": ROLE, "path": str(WORK),
                         "weights_sha256": sha(SHARD), "parameters": count, "tensors": 355, "changed_gain_elements": bits,
                         "config_sha256": sha(WORK / "config.json"), "tokenizer_sha256": sha(WORK / "tokenizer.json"),
                         "elapsed_seconds": monotonic() - start})
    print("physical matched control", sha(RECEIPT), READ(RECEIPT)["weights_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "construct", "export"))
    stage = parser.parse_args().stage
    torch.set_num_threads(5)
    {"freeze": freeze, "construct": construct, "export": export}[stage]()
