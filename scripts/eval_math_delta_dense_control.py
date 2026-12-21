"""Match the selected displacement with one dense, weight-only interpolation coefficient."""

import argparse
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from scripts import math_counterfactual_protocol as decode
from scripts import math_delta_path_fold as family
from scripts import math_delta_path_protocol as original
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events

STEM = "math_delta_dense_control"
NAME = "dense-equal-step"
LOCK = REPORTS / f"{STEM}_lock.json"
EVAL_LOCK = REPORTS / f"{STEM}_evaluation_lock.json"
FIT = REPORTS / f"{STEM}_weight_fit.json"
SCORES = REPORTS / f"{STEM}_scores.json"
ROOT = Path(f"results/ifeval_fusion/{STEM}")
ART = Path(f"/tmp/dry_disutil_20261218/{STEM}") / NAME
TARGET = 11.9199514
TOL = 0.005
EARLY_TOL = 0.0002
MAX_ROUNDS = 32
MBPP_SEED = 20270119
REPS = 10000
COUNT = 7_298_011_136
HOLDOUT_LOCK_SHA = "08ded908ebf5e82d563f596efacef618861f77f4e69f39e3405facf4ed916a2d"


def freeze():
    ref = original.receipt("directional")
    source = read_json(ref)
    cost = sum(source["actual_squared_displacement"])
    if abs(cost - TARGET) > 1e-6 or source["changed_tensors"] == []:
        raise ValueError("the named directional dose does not equal the fixed control target")
    verify(original.LOCK, HOLDOUT_LOCK_SHA)
    groups = family.task_groups()
    if len(groups) != 224 or len(set(groups.values())) != 8:
        raise ValueError("the exact projection inventory changed")
    fixed = {
        "script_sha256": sha(Path(__file__)),
        "group_source_sha256": sha(Path(family.__file__)),
        "directional_dose_receipt_sha256": sha(ref),
        "directional_exact_energy": cost,
        "target_rounded_for_registration": TARGET,
        "relative_tolerance": TOL,
        "early_stop_relative_tolerance": EARLY_TOL,
        "max_binary_probes": MAX_ROUNDS,
        "formula": "BF16(torch.lerp(Code.float(),Math3.1.float(),one coefficient)) across the complete projection inventory",
        "source_sha256": {name: sha(original.receipt(name)) for name in ("code", "math31")},
        "groups": groups,
        "nonprojection_source": "code",
        "calibration_tokens": 0,
        "parameter_count": COUNT,
    }
    if LOCK.exists():
        if read_json(LOCK) != fixed:
            raise ValueError("weight-only control registration changed")
    else:
        write_json(LOCK, fixed)
    return fixed


def mixed(a, b, coef):
    return torch.lerp(a.float(), b.float(), coef).to(torch.bfloat16)


def energy(a, b, coef):
    return (mixed(a, b, coef).float() - a.float()).square().sum(dtype=torch.float64)


def index32(value):
    return struct.unpack(">I", struct.pack(">f", value))[0]


def alpha32(bits):
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def sources(frozen):
    result = {}
    for name, digest in frozen["source_sha256"].items():
        receipt = original.receipt(name)
        verify(receipt, digest)
        reader = Weights(receipt.parent)
        for part, d in reader.provenance()["weights"].items():
            verify(reader.path / part, d)
        result[name] = reader
    if result["code"].mapping.keys() != result["math31"].mapping.keys():
        raise ValueError("teacher projection keys are incompatible")
    return result


@torch.inference_mode()
def construct(device):
    frozen = freeze()
    model = sources(frozen)
    keys = frozen["groups"]
    a, b = (model[n] for n in ("code", "math31"))
    stop = torch.device(device)
    if stop.type == "cuda":
        free, _ = torch.cuda.mem_get_info(stop)
        if free < 31 * 1024**3:
            raise ValueError(
                f"the pinned GPU needs 31 GiB to keep both source projections, found {free / 1024**3:.2f}"
            )
    clean = {}
    for k in keys:
        p, q = a.tensor(k, stop), b.tensor(k, stop)
        if p.dtype != torch.bfloat16 or q.dtype != p.dtype or p.shape != q.shape:
            raise ValueError(f"incompatible BF16 source projection {k}")
        clean[k] = (p, q)
    probes = []

    def evaluate(alpha):
        work = torch.zeros((), dtype=torch.float64, device=stop)
        for pre, donor in clean.values():
            work += energy(pre, donor, alpha)
        value = float(work)
        probes.append({"coefficient": alpha, "energy": value, "relative_error": abs(value - TARGET) / TARGET})
        print("dose probe", len(probes), alpha, value, flush=True)
        return value

    full = evaluate(1.0)
    if not 0 < TARGET <= full:
        raise ValueError("the fixed dose is not bracketed by the two checkpoints")
    half = evaluate(0.5)
    left, right = (index32(0.5), index32(1.0)) if half < TARGET else (index32(0.0), index32(0.5))
    natural_guess = index32((TARGET / full) ** 0.5)
    if left < natural_guess < right:
        score = evaluate(alpha32(natural_guess))
        if score < TARGET:
            left = natural_guess
        else:
            right = natural_guess
    for _ in range(MAX_ROUNDS):
        if right - left <= 1 or min(row["relative_error"] for row in probes) <= EARLY_TOL:
            break
        mid = (left + right) // 2
        alpha = alpha32(mid)
        score = evaluate(alpha)
        if abs(score - TARGET) <= EARLY_TOL * TARGET:
            break
        if score < TARGET:
            left = mid
        else:
            right = mid
    choice = min(probes, key=lambda row: (row["relative_error"], row["coefficient"]))
    if not 0 < choice["coefficient"] <= 1:
        raise ValueError("an actual nonzero interpolation is required")
    alpha = choice["coefficient"]
    ART.mkdir(parents=True, exist_ok=True)
    if (ART / "fusion.json").exists():
        raise FileExistsError(ART)
    rec = {
        "method": NAME,
        "lock_sha256": sha(LOCK),
        "shards": {},
        "coefficient": alpha,
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    records = {}
    for shard in sorted(set(a.mapping.values())):
        with safe_open(a.path / shard, framework="pt", device="cpu") as old:
            entries = old.keys()
            out = {}
            for key in entries:
                if key in clean:
                    p, q = clean[key]
                    new = mixed(p, q, alpha)
                    diff = new.float() - p.float()
                    records[key] = {
                        "energy": float(diff.square().sum(dtype=torch.float64)),
                        "changed_coordinates": int(diff.count_nonzero()),
                        "coordinates": diff.numel(),
                        "group": keys[key],
                    }
                    out[key] = new.cpu()
                else:
                    out[key] = old.get_tensor(key)
            _serialize(ART, shard, out, rec)
        print("sealed shard", shard, rec["shards"][shard], flush=True)
    realized = sum(v["energy"] for v in records.values())
    if len(records) != len(keys) or rec["index"]["metadata"]["total_parameters"] != COUNT:
        raise ValueError("the required same-parameter projection inventory was not serialized")
    if abs(realized - choice["energy"]) > 1e-8:
        raise ValueError("export did not reproduce the dose probe")
    measured = {
        "lock_sha256": sha(LOCK),
        "coefficient": alpha,
        "target": TARGET,
        "unrounded_endpoint_coefficient_estimate": (TARGET / full) ** 0.5,
        "realized_energy": realized,
        "relative_error": choice["relative_error"],
        "within_registered_tolerance": choice["relative_error"] <= TOL,
        "full_endpoint_energy": full,
        "half_endpoint_energy": half,
        "coefficient_grid": "positive FP32 bit order",
        "final_bracket": [alpha32(left), alpha32(right)],
        "bracketing_points_adjacent": right - left <= 1,
        "dose_probes": probes,
        "unchanged_tensor_count": len(a.mapping) - len(keys),
        "changed_matrix_count": sum(v["changed_coordinates"] > 0 for v in records.values()),
        "changed_coordinate_count": sum(v["changed_coordinates"] for v in records.values()),
        "group_energy": [sum(v["energy"] for v in records.values() if v["group"] == i) for i in range(8)],
        "per_projection": records,
    }
    write_json(FIT, measured)
    rec.update(
        fit_sha256=sha(FIT), actual_squared_displacement=realized, unchanged=len(a.mapping) - len(keys)
    )
    paths = ROOT / "manifests"
    paths.mkdir(parents=True, exist_ok=True)
    finalize(NAME, a, ART, {"results": str(paths)}, rec)
    print("dense checkpoint ready", sha(ART / "fusion.json"), alpha, realized, flush=True)


def holdout():
    freeze()
    meta = read_json(ART / "fusion.json")
    verify(LOCK, meta["lock_sha256"])
    verify(FIT, meta["fit_sha256"])
    previous, settings, tok = original.plan()
    rows = previous["cohort"]["holdout"]
    target_ids = {r["row"]["id"]: r["row"]["task"] for r in rows}
    if len(target_ids) != 88 or list(target_ids.values()).count("gsm_diag") != 64:
        raise ValueError("wrong preregistered 64+24")
    references = {}
    for name in original.ROLES:
        source = original.checked_run("holdout", name)
        if {r["id"]: r["task"] for r in source["rows"]} != target_ids:
            raise ValueError(f"cached {name} never ran this frozen cohort")
        references[name] = {
            "run_sha256": sha(original.data_path("holdout", name)),
            "model_sha256": sha(original.receipt(name)),
        }
    exact = {
        "weight_only_lock_sha256": sha(LOCK),
        "fit_sha256": sha(FIT),
        "candidate_checkpoint_sha256": sha(ART / "fusion.json"),
        "external_protocol_sha256": HOLDOUT_LOCK_SHA,
        "generator_sha256": sha(Path(decode.__file__)),
        "task_settings": settings,
        "baseline_cached": references,
        "coefficient": meta["coefficient"],
        "comparison": "preexisting 64+24 only; uniform coefficient computed before evaluation; no formal test",
    }
    if EVAL_LOCK.exists():
        if read_json(EVAL_LOCK) != exact:
            raise ValueError("the existing evaluation enrollment changed")
    else:
        write_json(EVAL_LOCK, exact)
    return exact, rows, settings, tok


@torch.inference_mode()
def run(device):
    enrollment, cohort, settings, tok = holdout()
    ref = ART / "fusion.json"
    value = read_json(ref)
    for name, hash_ in value["shards"].items():
        verify(ART / name, hash_)
    model = load_model(ART, device)
    if sum(p.numel() for p in model.parameters()) != COUNT:
        raise ValueError("wrong fitted physical parameter count")
    rows, sentinel = decode.generate(model, cohort, tok, settings)
    path = ROOT / "holdout_dense.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(
        path,
        {
            "evaluation_lock_sha256": sha(EVAL_LOCK),
            "checkpoint_sha256": enrollment["candidate_checkpoint_sha256"],
            "preflight": sentinel,
            "rows": rows,
        },
    )
    print("dense fixed holdout", len(rows), sha(path), sentinel, flush=True)


def report():
    locked, cohort, _, _ = holdout()
    path = ROOT / "holdout_dense.json"
    edited = read_json(path)
    verify(EVAL_LOCK, edited["evaluation_lock_sha256"])
    verify(ART / "fusion.json", edited["checkpoint_sha256"])
    if not all(x < 0.06 for x in edited["preflight"]["relative_logits"]):
        raise ValueError("dense model did not pass original Flash numerical tolerance")
    rows = {
        name: {r["id"]: r for r in original.checked_run("holdout", name)["rows"]} for name in original.ROLES
    }
    rows["dense"] = {r["id"]: r for r in edited["rows"]}
    cases = {e["row"]["id"]: e["row"] for e in cohort}
    if len(edited["rows"]) != 88 or rows["dense"].keys() != cases.keys():
        raise ValueError("wrong dense heldout results")
    math_ids = [i for i, r in cases.items() if r["task"] == "gsm_diag"]
    code_ids = [i for i, r in cases.items() if r["task"] == "mbpp_diag"]
    definitions = {
        "numeric": (math_ids, lambda r: bool(r["correct"])),
        "completed": (math_ids, lambda r: bool(r["correct"] and r["finish"] != "length")),
        "executed": (code_ids, lambda r: bool(r["correct"])),
    }
    rng = np.random.default_rng(MBPP_SEED)
    mi = rng.integers(0, len(math_ids), size=(REPS, len(math_ids)))
    ci = rng.integers(0, len(code_ids), size=(REPS, len(code_ids)))
    values, summary = {}, {}
    for key, (ids, f) in definitions.items():
        v = {name: np.array([f(data[i]) for i in ids], dtype=np.int8) for name, data in rows.items()}
        values[key] = v
        table = {}
        for ref in ("directional", "uniform", "code", "math31"):
            d = v["dense"] - v[ref]
            interval = (
                100 * np.quantile(d[ci if key == "executed" else mi].mean(1), [0.025, 0.975])
            ).tolist()
            table[ref] = {
                "delta_pp": float(100 * d.mean()),
                "paired_95_pp": interval,
                "gains": int((d > 0).sum()),
                "losses": int((d < 0).sum()),
            }
        summary[key] = {
            "n": len(ids),
            "counts": {name: int(a.sum()) for name, a in v.items()},
            "dense_vs_each": table,
        }
    for metric in ("numeric", "completed"):
        macro = {n: float(50 * (values[metric][n].mean() + values["executed"][n].mean())) for n in rows}
        compared = {}
        for ref in ("directional", "uniform", "code", "math31"):
            d = values[metric]["dense"] - values[metric][ref]
            e = values["executed"]["dense"] - values["executed"][ref]
            compared[ref] = {
                "delta_pp": macro["dense"] - macro[ref],
                "paired_95_pp": (50 * np.quantile(d[mi].mean(1) + e[ci].mean(1), [0.025, 0.975])).tolist(),
            }
        summary[f"{metric}_code_macro"] = {"percent": macro, "dense_vs_each": compared}
    formatting = {}
    for name, a in rows.items():
        formatting[name] = {
            "math_correct_explicit": sum(
                any(e["category"] == "explicit_final" for e in events(a[k]["text"], cases[k]["answer"]))
                for k in math_ids
            ),
            "math_cap": sum(a[k]["finish"] == "length" for k in math_ids),
            "generated_math_tokens": sum(a[k]["total_new"] for k in math_ids),
            "generated_code_tokens": sum(a[k]["total_new"] for k in code_ids),
            "executed_ids": [i for i in code_ids if a[i]["correct"]],
        }
    scores = {
        "eval_sha256": sha(EVAL_LOCK),
        "dense_receipt_sha256": sha(path),
        "preflight": edited["preflight"],
        "coefficient": locked["coefficient"],
        "summary": summary,
        "formatting": formatting,
        "per_item": {
            n: [{k: v for k, v in rows[n][i].items() if k not in ("text", "generated")} for i in cases]
            for n in rows
        },
    }
    write_json(SCORES, scores)
    print("dense holdout summary", summary, formatting, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "construct", "run", "report"))
    p.add_argument("--device", default="cuda:4")
    a = p.parse_args()
    if a.action == "freeze":
        freeze()
        print("weight-only registration", sha(LOCK), flush=True)
    elif a.action == "construct":
        construct(a.device)
    elif a.action == "run":
        run(a.device)
    else:
        report()


if __name__ == "__main__":
    main()
