"""Compare the existing low-data TF-OPD entity on the frozen MATH/APPS transfer queue."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_transfer_budget as reference
from scripts.ifeval_run import sha, verify, write_json

REPORT = reference.REPORT / "tf_opd_comparison"
WORK = reference.WORK / "tf_opd_comparison"
LOCK = REPORT / "protocol.json"
FUSION = "fixed_masked"
TF = "tf_opd_local"
TEACHERS = ("code31", "math31")
PRIMARY = Path("reports/delta_geometry/tf_opd_code31_reference")
MODEL = PRIMARY / "formal_reference/checkpoint.json"
GPU = 4
read = reference.read


def freeze():
    original = reference.freeze()
    original_scores = reference.REPORT / "scores.json"
    scored = read(original_scores)
    verify(reference.LOCK, scored["protocol_sha256"])
    entity = read(MODEL)
    fitted = read(PRIMARY / "tf_opd.json")
    for calibration_role, reference_role in zip(("code", "math31"), TEACHERS, strict=True):
        if fitted["sources"][calibration_role] != original["models"][reference_role]["shards"]:
            raise ValueError("The local TF-OPD and current fusion must use the identical published teachers")
    verify(PRIMARY / "tf_opd.json", entity["source_receipt_sha256"])
    location = Path(entity["path"])
    verify(location / "config.json", entity["config_sha256"])
    verify(location / "tokenizer.json", entity["tokenizer_sha256"])
    if entity["source_shards"] != fitted["shards"] or entity["parameters"] != original["parameters"]:
        raise ValueError("The existing BF16 formal TF-OPD is not the exact admitted 10-trajectory entity")
    token = Tokenizer.from_file(str(location / "tokenizer.json"))
    retained = read(PRIMARY / "fit_verified.json")["inputs"]
    source_pool = read(PRIMARY / "plan.json")["pool"]
    sources = {item["row"]["id"]: item["row"]["question"] for pool in (source_pool, retained)
               for rows in pool.values() for item in rows}
    messages = set(sources.values())
    for domain, cases in original["dataset"].items():
        for q in cases:
            if q["id"] in sources or q["question"] in messages:
                raise ValueError(f"TF-OPD calibration overlap with the existing transfer queue: {domain}/{q['id']}")
            if token.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]:
                raise ValueError(f"TF-OPD expects a different frozen model input: {domain}/{q['id']}")
    raw = {}
    for role, paths in scored["native_raw_sha256"].items():
        raw[role] = {}
        for domain, digest in paths.items():
            path = reference.WORK / f"{role}_{domain}.json"
            verify(path, digest)
            raw[role][domain] = {"path": str(path), "sha256": digest}
    items = (Path(__file__), reference.LOCK, original_scores, MODEL, PRIMARY / "fit_verified.json",
             PRIMARY / "plan.json", PRIMARY / "tf_opd.json", Path(reference.__file__))
    spec = {"path": str(location), "receipt": str(MODEL), "shards": {"model.safetensors": entity["weights_sha256"]}}
    lock = {"pins": {str(p): sha(p) for p in items}, "native_archive": raw,
            "checkpoint": spec, "original_evaluation_sha256": sha(reference.LOCK), "parameters": original["parameters"],
            "construction": {"replay_tokens": fitted["full_current_input_tokens"],
                             "retained_trajectories": {key: len(rows) for key, rows in retained.items()},
                             "backward_steps": fitted["backward_steps"], "exact_pool_text_or_id_overlap": 0},
            "scope": "Run only the frozen local low-data TF-OPD checkpoint on all 160 MATH plus 125 APPS prompts. "
                     "Use the original native evaluator, original batch and position budgets verbatim. "
                     "Archive raw teacher, fusion, reverse and TIES by ID. Report paired TF-OPD vs fixed, both "
                     "reciprocal arms and TIES, per-task oracle coverage, and per-replicate best full teacher. "
                     "All APPS and just the 45 originally novel APPS cases use prespecified summary groups. "
                     "No refitting, no sweep, no reveal of a new independent checkpoint claim."}
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        if read(LOCK) != lock:
            raise ValueError("The transfer baseline registry changed after freeze")
    else:
        write_json(LOCK, lock)
    runtime = original | {"models": original["models"] | {TF: spec}}
    return lock, runtime


def arrays(runtime, data, domains):
    boot = runtime["bootstrap"]
    rng = np.random.default_rng(boot["seed"])
    point, sampled, masks = {}, {}, {}
    for domain, which in domains.items():
        samples = rng.integers(len(which), size=(boot["rounds"], len(which)))
        numbers = {role: np.array([rows[i]["correct"] and (domain == "code" or rows[i]["finish"] == "eos")
                                   for i in which]) for role, rows in data[domain].items()}
        point[domain] = {r: float(100 * x.mean()) for r, x in numbers.items()}
        sampled[domain] = {r: 100 * x[samples].mean(1) for r, x in numbers.items()}
        masks[domain] = numbers
    return point, sampled, masks


def compare_macro(total, drawn, a, b):
    if b == "best_teacher":
        base_point = max(total[t] for t in TEACHERS)
        base_draw = np.maximum.reduce([drawn[t] for t in TEACHERS])
    else:
        base_point, base_draw = total[b], drawn[b]
    return {"pp": total[a] - base_point,
            "ci95_pp": np.quantile(drawn[a] - base_draw, (.025, .975)).tolist()}


def summarize(runtime, data):
    result = {}
    for subset in ("all", "new_code"):
        domains = {d: [q["id"] for q in rows if subset == "all" or d == "math" or q["cohort"] == "new"]
                   for d, rows in runtime["dataset"].items()}
        points, samples, masks = arrays(runtime, data, domains)
        roles = list(points["math"])
        total = {r: float(np.mean([p[r] for p in points.values()])) for r in roles}
        drawn = {r: np.mean([p[r] for p in samples.values()], axis=0) for r in roles}
        pairs = [(FUSION, "best_teacher"), (FUSION, "ties"), ("teacher_skew", "best_teacher")]
        if TF in roles:
            pairs += [(FUSION, TF), ("teacher_skew", TF), (TF, "ties"), (TF, "best_teacher")]
        coverage = {}
        for d, matrix in masks.items():
            teacher_a, teacher_b = (matrix[t] for t in TEACHERS)
            neither = ~(teacher_a | teacher_b)
            buckets = {"both": teacher_a & teacher_b, "code_only": teacher_a & ~teacher_b,
                       "math_only": teacher_b & ~teacher_a, "neither": neither}
            coverage[d] = {bucket: {"cases": int(mask.sum()), "success_by_role": {
                role: int((value & mask).sum()) for role, value in matrix.items()}} for bucket, mask in buckets.items()}
        result[subset] = {"counts": {d: {r: int(m.sum()) for r, m in values.items()} for d, values in masks.items()},
                          "equal_macro_pp": total, "coverage": coverage,
                          "paired_pp": {f"{a}_vs_{b}": compare_macro(total, drawn, a, b) for a, b in pairs}}
    return result


def audit(lock, runtime):
    archived = {d: {r: reference.evidence(runtime, r, d) for r in lock["native_archive"]}
                for d in runtime["dataset"]}
    report = {"protocol_sha256": sha(LOCK), "source_coverage": summarize(runtime, archived)}
    write_json(REPORT / "source_winners.json", report)
    return archived


def run(lock, runtime):
    data = audit(lock, runtime)
    with Path(f"/tmp/dry_disutil_20261218/cuda{GPU}.lease").open("r+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(GPU)
        free, _ = torch.cuda.mem_get_info()
        if free < 38 * 2**30:
            raise RuntimeError(f"CUDA4 has only {free} free bytes for the frozen long-buffer shape")
        with patch.multiple(reference, LOCK=LOCK, WORK=WORK, freeze=lambda: runtime):
            reference.run(TF, GPU)
            for domain in data:
                data[domain][TF] = reference.evidence(runtime, TF, domain)
    write_json(REPORT / "results.json", {"protocol_sha256": sha(LOCK), "results": summarize(runtime, data),
                                        "tf_opd_raw_sha256": {d: sha(WORK / f"{TF}_{d}.json") for d in data}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    locked, runtime = freeze()
    print("TF-OPD transfer baseline lock", sha(LOCK), flush=True)
    if args.action == "run":
        run(locked, runtime)
    else:
        audit(locked, runtime)
