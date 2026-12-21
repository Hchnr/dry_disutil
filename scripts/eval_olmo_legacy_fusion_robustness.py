"""Audit the legacy stock-fusion win on independently frozen math and stronger code tests."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill import generation
from drydistill.generation_report import bootstrap
from scripts import eval_native_fusion_trajectories as native
from scripts import eval_olmo31_donor_robustness as robustness
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

REPORT = native.REPORT / "robustness"
WORK = native.WORK / "robustness"
LOCK = REPORT / "protocol.json"
ROLES = {"legacy_code": Path("data/models/olmo-code"), "math": Path("data/models/olmo-math31"),
         "attenuated": native.MODELS["lift_legacy"]}


def freeze():
    if LOCK.is_file():
        plan = read_json(LOCK)
        for path, digest in plan["sources"].items():
            verify(Path(path), digest)
        return plan
    benchmark = robustness.freeze()
    formal = native.freeze()
    controls = {"legacy_code": formal["controls"]["code"], "math": formal["controls"]["math"]}
    origin = native.WORK / "lift_legacy"
    student_path = origin / "formal.jsonl"
    verify(student_path, read_json(origin / "formal.done.json")["sha256"])
    files = (Path(__file__), Path(robustness.__file__), robustness.LOCK, native.LOCK, native.REPORT / "scores.json",
             native.REPORT / "lift_legacy.json", student_path, origin / "formal.done.json",
             robustness.REPORT / "canonical_code_audit.json", *(p / "tokenizer.json" for p in ROLES.values()))
    plan = {k: benchmark[k] for k in ("settings", "math_ids", "math_prompt_sha256", "code_exact_prompt_ids", "bootstrap")}
    plan |= {"sources": {str(p): sha(p) for p in files}, "controls": controls, "code_student_source": str(student_path),
             "roles": list(ROLES), "scope": "Audit the existing legacy positive result. The exact same preselected 200 "
                      "GSM-Symbolic variants and canonical-compatible 158 extended HumanEval assertions from the latest "
                      "factorial study. No additional weight construction or formal prompt selection. "
                      "Primary robustness contrast uses completed numerical answers and strengthened execution, compared "
                      "to the maximum of the paired constituent teachers per replicate."}
    return native.original.budget.energy.previous.seal(LOCK, plan)


def verification(role, path):
    if role == "attenuated":
        d = read_json(native.REPORT / "lift_legacy.json")
        verify(path / "model.safetensors", d["weights_sha256"])
        verify(path / "config.json", d["config_sha256"])
        return d["weights_sha256"]
    if role == "math":
        return robustness.verification(role, path)
    manifest = path / "source.json"
    for entry in read_json(manifest)["entries"]:
        if entry["path"].endswith(".safetensors"):
            verify(path / entry["path"], entry["lfs"]["oid"])
    return sha(manifest)


def run(role, device):
    locked = freeze()
    with patch.multiple(robustness, REPORT=REPORT, WORK=WORK, LOCK=LOCK, freeze=lambda: locked,
                        models=lambda: ROLES, verification=verification):
        robustness.run_math(role, device)


def code(plan):
    cache = REPORT / "code_verdicts.json"
    if cache.is_file():
        saved = read_json(cache)
        verify(LOCK, saved["protocol_sha256"])
        return saved["verdicts"]
    stored = {}
    for role, inputs in plan["controls"].items():
        for file, digest in inputs.items():
            verify(Path(file), digest)
        stored[role] = next(Path(k) for k in inputs if k.endswith("formal.jsonl"))
    stored["attenuated"] = Path(plan["code_student_source"])
    output = {role: {r["id"]: r for r in map(json.loads, f.read_text().splitlines()) if r["task"] == "humaneval"}
              for role, f in stored.items()}
    audit = read_json(robustness.REPORT / "canonical_code_audit.json")
    raw, original = robustness.code_items()
    ids = sorted(i for i in plan["code_exact_prompt_ids"] if audit["verdicts"][i] == "pass")
    if any(set(r) != set(original) for r in output.values()):
        raise ValueError("Missing original coding outputs for enhanced recheck")

    def verdict(job):
        role, i = job
        completion = output[role][i]
        if not completion["correct"]:
            return "base_failed"
        return generation.score(original[i] | {"tests": [robustness.augmented_test(raw[i])]}, completion["text"])["verdict"]

    jobs = [(role, i) for role in ROLES for i in ids]
    with ThreadPoolExecutor(max_workers=6) as pool:
        gathered = dict(zip(jobs, pool.map(verdict, jobs), strict=True))
    verdicts = {role: {i: gathered[role, i] for i in ids} for role in ROLES}
    print({role: sum(result == "pass" for result in row.values()) for role, row in verdicts.items()}, flush=True)
    write_json(cache, {"protocol_sha256": sha(LOCK), "verdicts": verdicts})
    return verdicts


def report():
    plan = freeze()
    math = {}
    for role in ROLES:
        if role == "math":
            path = robustness.WORK / "math-symbolic.json"
            lock = robustness.LOCK
        else:
            path = WORK / f"{role}-symbolic.json"
            lock = LOCK
        data = read_json(path)
        verify(lock, data["protocol_sha256"])
        if sorted(r["id"] for r in data["rows"]) != sorted(plan["math_ids"]):
            raise ValueError("Symbolic coverage differs from the preregistered sample")
        math[role] = {r["id"]: r for r in data["rows"]}
    codes = code(plan)
    execution = np.array([[status == "pass" for status in by_id.values()] for by_id in codes.values()], dtype=float)
    scores = {}
    for label in ("raw", "completed"):
        scores_by_variant = np.array([[r[i]["correct"] and (label == "raw" or r[i]["finish"] != "length")
                                       for i in plan["math_ids"]] for r in math.values()], dtype=float)
        cluster = scores_by_variant.reshape(len(ROLES), 100, 2).mean(2)
        points, draws = bootstrap({"symbolic": cluster, "augmented_code": execution}, *plan["bootstrap"])
        scores[label] = {"math_correct": dict(zip(ROLES, map(int, scores_by_variant.sum(1)), strict=True)),
                         "code_pass": dict(zip(ROLES, map(int, execution.sum(1)), strict=True)),
                         "best_source": {k: paired(v[-1]-v[:-1].max(), draws[k][-1]-draws[k][:-1].max(axis=0))
                                         for k, v in points.items()}}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "scores": scores, "code_verdicts": codes,
                                       "symbolic_items": len(plan["math_ids"]), "code_items": execution.shape[1]})
    print(scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "code", "report"))
    parser.add_argument("--role", choices=("legacy_code", "attenuated"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "code":
        code(freeze())
    elif args.action == "report":
        report()
    elif args.role:
        run(args.role, args.device)
    else:
        parser.error("select one legacy checkpoint")
