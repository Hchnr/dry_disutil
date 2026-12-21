"""Compare ordinary late attention interpolation at the selected actual BF16 dose."""
import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation_report import bootstrap
from scripts import math_revision_trajectory_protocol as protocol
from scripts.eval_math_delta_dense_control import alpha32, index32, mixed
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events
from scripts.report_math_code_channel_formal import paired

NAME = "matched-direct-code31"
COUNTERPART = "guarded-code31"
FOLDER = protocol.FOLDER
TARGET = protocol.ARTIFACTS / NAME
LOCK = FOLDER / "matched_direct_plan.json"
FIT = FOLDER / "matched_direct_weights.json"
ASSESS = FOLDER / "matched_direct_scores.json"
DOSE = 0.98340868
TOLERANCE = 0.005
LAYERS = tuple(range(24, 32))
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
KEYS = tuple(f"model.layers.{n}.self_attn.{p}.weight" for n in LAYERS for p in PROJECTIONS)
BUDGET = 7_298_011_136


def freeze():
    locked = protocol.freeze()
    fit_file = FOLDER / "supplemented_fit.json"
    reference_path = protocol.receipt(COUNTERPART)
    reference = read_json(reference_path)
    state = reference["chosen_states"]
    dose = reference["actual_group_squared_movement"]
    verify(protocol.LOCK, reference["lock_sha256"])
    verify(fit_file, reference["fit_sha256"])
    if state != [0, 0, 0, 0, 0, 0, 2, 0] or abs(sum(dose) - DOSE) > 1e-7 or sum(dose) != dose[6]:
        raise ValueError("The intended late-attention arm or recorded dose changed")
    frozen = {
        "script_sha256": sha(__file__), "protocol_sha256": sha(protocol.LOCK),
        "guarded_fit_sha256": sha(fit_file), "guarded_model_sha256": sha(reference_path),
        "ordinary_reference": read_json(fit_file)["group_move_energy"][6][0],
        "reference_actual_dose": sum(dose), "target": DOSE, "relative_tolerance": TOLERANCE,
        "teachers": {r: locked["models"][r] for r in ("code", "math")},
        "edited_key_inventory": list(KEYS), "parameter_budget": BUDGET, "fit_tokens": 0,
        "numerics": "One torch.lerp FP32 coefficient cast to BF16 using standard rounding. "
                    "Find both adjacent nonnegative float32 coefficients across the target. "
                    "Choose the closest actual movement, breaking exact ties toward lower alpha.",
        "development_reserve": "Both preexisting cohorts are scored only once the fixed ordinary entity is exported.",
    }
    if LOCK.exists():
        if read_json(LOCK) != frozen:
            raise ValueError("The matched-direct lock changed")
    else:
        write_json(LOCK, frozen)
    return frozen


def tensor_storage_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


@torch.inference_mode()
def export(device, frozen):
    if (TARGET / "fusion.json").exists():
        parent = read_json(TARGET / "fusion.json")
        verify(LOCK, parent["control_lock_sha256"])
        verify(FIT, parent["weight_fit_sha256"])
        print("reused frozen entity", sha(TARGET / "fusion.json"), flush=True)
        return
    models = {r: Weights(protocol.MODELS[r]) for r in ("code", "math")}
    for alias, model in models.items():
        verify(protocol.receipt(alias), frozen["teachers"][alias])
        for part, digest in model.source["weights"].items():
            verify(model.path / part, digest)
    anchor, donor = models.values()
    if anchor.keys != donor.keys or len(anchor.keys) != 355 or not set(KEYS) <= set(anchor.keys):
        raise ValueError("The teacher supports or unchanged tensor inventory differ")
    torch.cuda.set_device(device)
    note = {"method": NAME, "lock_sha256": sha(protocol.LOCK), "control_lock_sha256": sha(LOCK),
            "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    TARGET.mkdir(parents=True, exist_ok=True)
    protocol.WORK.mkdir(parents=True, exist_ok=True)
    probes, stats = {}, {}
    with ExitStack() as stack:
        opened = [{p: stack.enter_context(safe_open(m.path / p, device="cpu", framework="pt"))
                   for p in sorted(set(m.mapping.values()))} for m in models.values()]
        endpoints = {}
        for k in KEYS:
            a, b = [handle[model.mapping[k]].get_tensor(k).to(device)
                    for model, handle in zip(models.values(), opened, strict=True)]
            if a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.shape != b.shape:
                raise ValueError(f"Incompatible source tensor {k}")
            endpoints[k] = (a, b)

        def measure(bits):
            if bits in probes:
                return probes[bits]
            alpha = alpha32(bits)
            actual = torch.zeros((), dtype=torch.float64, device=device)
            for a, b in endpoints.values():
                actual += (mixed(a, b, alpha).float() - a.float()).square().sum(dtype=torch.float64)
            probes[bits] = float(actual)
            print("weight-only alpha", alpha, "energy", probes[bits], flush=True)
            return probes[bits]

        standard = measure(index32(0.625))
        if abs(standard - frozen["ordinary_reference"]) > 1e-8:
            raise ValueError("The original ordinary direction cannot be reproduced")
        left, right = index32(0.0), index32(0.625)
        if not measure(left) < DOSE <= standard:
            raise ValueError("The requested energy is outside the bracket")
        while right - left > 1:
            middle = (left + right) // 2
            if measure(middle) < DOSE:
                left = middle
            else:
                right = middle
        if any(b < a for a, b in zip([probes[k] for k in sorted(probes)][:-1],
                                     [probes[k] for k in sorted(probes)][1:])):
            raise ValueError("The probe energies violated their monotone ordering")
        selected = min((left, right), key=lambda i: (abs(probes[i] - DOSE), i))
        alpha = alpha32(selected)
        relative = (probes[selected] - DOSE) / DOSE
        print("selected ordinary BF16 grid", alpha, probes[selected], relative, "adjacent", alpha32(left), alpha32(right),
              flush=True)
        for part, handle in opened[0].items():
            keys = handle.keys()
            if not set(keys) & set(KEYS):
                dest = TARGET / part
                shutil.copyfile(anchor.path / part, dest)
                verify(dest, anchor.source["weights"][part])
                note["shards"][part] = anchor.source["weights"][part]
                for key in keys:
                    value = handle.get_tensor(key)
                    note["index"]["weight_map"][key] = part
                    note["index"]["metadata"]["total_size"] += value.numel() * value.element_size()
                    note["index"]["metadata"]["total_parameters"] += value.numel()
                continue
            values = {}
            for key in keys:
                if key not in endpoints:
                    values[key] = handle.get_tensor(key)
                    continue
                a, b = endpoints[key]
                value = mixed(a, b, alpha)
                step = value.float() - a.float()
                stats[key] = {"squared_movement": float(step.square().sum(dtype=torch.float64)),
                              "changed_coordinates": int(step.count_nonzero())}
                values[key] = value.cpu()
            final, _ = _serialize(TARGET, part, values, note)
            with safe_open(final, device="cpu", framework="pt") as disk:
                if any(not tensor_storage_equal(disk.get_tensor(k), value) for k, value in values.items()):
                    raise ValueError(f"Exported values differ in {part}")
        full = sum(q["squared_movement"] for q in stats.values())
        count = note["index"]["metadata"]["total_parameters"]
        if abs(full - probes[selected]) > 1e-8 or count != BUDGET or set(stats) != set(KEYS):
            raise ValueError("The serialized support, budget, or movement differs")
    fit = {
        "control_lock_sha256": sha(LOCK), "target": DOSE, "coefficient": alpha,
        "actual_squared_movement": full, "relative_error_signed": relative,
        "within_0p5pct": abs(relative) <= TOLERANCE,
        "bracket": [{"alpha": alpha32(k), "energy": probes[k], "float32_bits": k} for k in (left, right)],
        "probes": [{"alpha": alpha32(k), "energy": v} for k, v in probes.items()],
        "total_parameters": count, "unchanged_tensor_count": len(anchor.keys) - len(stats),
        "changed_tensor_count": sum(v["changed_coordinates"] != 0 for v in stats.values()),
        "changed_coordinates": sum(v["changed_coordinates"] for v in stats.values()), "like_for_like_matrices": stats,
        "coefficient_fit_tokens": 0,
    }
    write_json(FIT, fit)
    note.update(weight_fit_sha256=sha(FIT), coefficient=alpha, actual_group_squared_movement=[0.0]*6 + [full, 0.0],
                unchanged_tensor_count=fit["unchanged_tensor_count"])
    finalize(NAME, anchor, TARGET, {"results": str(protocol.WORK)}, note)
    print("sealed", sha(TARGET / "fusion.json"), "energy", full, flush=True)


def summaries(stage, generation_roles):
    locked = protocol.freeze()
    stage_runs = {r: protocol.checked(stage, r) for r in generation_roles}
    rows = locked["cohorts"][stage]
    by_model = {r: {x["id"]: x for x in run["rows"]} for r, run in stage_runs.items()}
    inventory = {x["row"]["id"] for x in rows}
    if any(set(data) != inventory or len(data) != len(stage_runs[r]["rows"]) for r, data in by_model.items()):
        raise ValueError("Invalid frozen assessment inventory")
    math = [c["row"] for c in rows if c["row"]["task"] == "gsm_diag"]
    code = [c["row"] for c in rows if c["row"]["task"] == "mbpp_diag"]
    points = {}
    for name, seq in by_model.items():
        raw = [seq[c["id"]]["correct"] for c in math]
        cap = [seq[c["id"]]["finish"] == "length" for c in math]
        complete = [x and not y for x, y in zip(raw, cap, strict=True)]
        explicit = [x and any(e["category"] == "explicit_final" for e in events(seq[c["id"]]["text"], c["answer"]))
                    for x, c in zip(raw, math, strict=True)]
        executed = [seq[c["id"]]["correct"] for c in code]
        points[name] = {
            "raw": raw, "completed": complete, "explicit": explicit,
            "explicit_completed": [x and y for x, y in zip(complete, explicit, strict=True)],
            "cap": cap, "execution": executed,
        }
    metrics = ("raw", "completed", "explicit", "explicit_completed", "cap", "execution")
    arrays = {x: np.asarray([points[r][x] for r in generation_roles], dtype=float) for x in metrics}
    mean, draw = bootstrap({"raw_math": arrays["raw"], "mbpp_execution": arrays["execution"]}, 10_000, 20261219)
    vs = {}
    test = generation_roles.index(NAME)
    for r in ("code", "math", COUNTERPART, "guarded-direct-code31"):
        if r not in generation_roles:
            continue
        n = generation_roles.index(r)
        info = {}
        for key, mat in arrays.items():
            p, d = bootstrap({key: mat}, 10_000, 20261219)
            better = mat[test] > mat[n]
            worse = mat[test] < mat[n]
            scope = code if key == "execution" else math
            info[key] = paired(p[key][test] - p[key][n], d[key][test] - d[key][n]) | {
                "gained_ids": [x["id"] for x, plus in zip(scope, better, strict=True) if plus],
                "lost_ids": [x["id"] for x, minus in zip(scope, worse, strict=True) if minus],
            }
        info["macro"] = paired(mean["specialty"][test] - mean["specialty"][n],
                               draw["specialty"][test] - draw["specialty"][n])
        vs[r] = info
    counts = {r: {k: int(v[i].sum()) for k, v in arrays.items()} for i, r in enumerate(generation_roles)}
    reference = counts["code"]
    chosen = counts[NAME]
    raw_up = chosen["raw"] - reference["raw"]
    complete_up = chosen["completed"] - reference["completed"]
    gate = raw_up >= 0 and complete_up >= 0 and (raw_up or complete_up) and (
        chosen["execution"] >= reference["execution"] and mean["specialty"][test] > mean["specialty"][:2].max()
    )
    return {"counts": counts, "denominators": [len(math), len(code)], "per_model_paired": vs,
            "raw_execution_equal_macro": dict(zip(generation_roles, map(float, mean["specialty"]), strict=True)),
            "macro_vs_best_teacher": paired(mean["specialty"][test] - mean["specialty"][:2].max(),
                                            draw["specialty"][test] - draw["specialty"][:2].max(axis=0)),
            "passes_existing_assessment_gate": bool(gate),
            "generation_sha256": {r: sha(protocol.WORK / f"{stage}_{r}.json") for r in generation_roles}}


def report():
    freeze()
    published = {}
    for stage in ("development", "reserve"):
        available = [r for r in (COUNTERPART, "guarded-direct-code31")
                     if (protocol.WORK / f"{stage}_{r}.json").is_file()]
        published[stage] = summaries(stage, ["code", "math", NAME, *available])
        print(stage, published[stage]["counts"], published[stage]["macro_vs_best_teacher"], flush=True)
    write_json(ASSESS, {
        "protocol_sha256": sha(protocol.LOCK), "control_lock_sha256": sha(LOCK), "weight_fit_sha256": sha(FIT),
        "checkpoint_sha256": sha(protocol.receipt(NAME)), "evaluation": published,
    })
    print("assessment sealed", sha(ASSESS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "report"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "report":
        report()
    else:
        plan = freeze()
        if args.action == "export":
            export(args.device, plan)
        else:
            print(sha(LOCK), flush=True)
