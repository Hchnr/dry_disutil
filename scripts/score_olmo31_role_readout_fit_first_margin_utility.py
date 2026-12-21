"""Apply the original full-choice utility gate to the exact fitted 1.6124% checkpoint."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.eval_report import paired_accuracy
from scripts import olmo31_role_readout_fit_first_margin as transfer
from scripts import score_olmo31_math_row_transplant_utility as previous
from scripts import score_olmo31_static_body_sensitive_utility as same_topology
from scripts.ifeval_run import sha, verify, write_json


REPORT = transfer.REPORT / "original_utility"
RESULT = transfer.WORK / "original_utility"
LOCK = REPORT / "protocol.json"
ASSIGNMENT = {"cuda:0": ["piqa", "arc_easy"], "cuda:1": ["hellaswag"]}


def freeze():
    source = transfer.freeze()
    physical = transfer.READ(transfer.PHYSICAL)
    verify(transfer.LOCK, physical["protocol_sha256"])
    original = previous.freeze()
    before = transfer.READ(same_topology.LOCK)
    old_report = same_topology.REPORT / "scores.json"
    final = transfer.READ(old_report)
    verify(same_topology.LOCK, final["protocol_sha256"])
    if original["gate"] != before["gate"] or original["datasets"] != before["datasets"]:
        raise ValueError("The published native old topology used a different gate or corpus")
    role = same_topology.trial.ROLE
    if (before["frozen_files"][role]["model.safetensors"]["sha256"] != source["old_compact"]["model_sha256"]
            or before["count"] != physical["physical_parameters"]):
        raise ValueError("The old score must refer to the original first-margin checkpoint of the same shape")
    tok = original["frozen_files"][previous.ROLE]["tokenizer.json"]["sha256"]
    if tok != physical["tokenizer_sha256"]:
        raise ValueError("The candidate tokenizer differs from the shared coordinate system")
    refs = (Path(__file__), transfer.PHYSICAL, transfer.LOCK, transfer.REGISTER, same_topology.LOCK,
            old_report, previous.LOCK, Path(previous.__file__))
    prior_raw = {}
    for task in previous.TASKS:
        folder = same_topology.RESULT / task / role
        raw = folder / f"{task}.jsonl"
        verify(raw, final["results"][task]["raw_sha256"])
        previous.gate.checked_runs(before, same_topology.RESULT, role, task)
        prior_raw[str(raw)] = final["results"][task]["raw_sha256"]
        prior_raw[str(folder / "collected.json")] = sha(folder / "collected.json")
    root = Path(physical["checkpoint"])
    files = {n: {"path": str(root / n), "sha256": physical["model_and_tokenizer_files"][n]["sha256"]}
             for n in ("config.json", "tokenizer.json", "mapping.json", "model.safetensors")}
    for name, proof in files.items():
        if name != "model.safetensors":
            verify(proof["path"], proof["sha256"])
    REPORT.mkdir(parents=True, exist_ok=True)
    marks = previous.identity(root / "model.safetensors")
    fixed = {k: original[k] for k in ("datasets", "scorer", "settings", "gate", "reference_outputs")}
    fixed |= {"count": physical["physical_parameters"], "model_paths": {transfer.ROLE: str(root)},
              "frozen_files": {transfer.ROLE: files}, "physical_model_sha256": physical["model_sha256"],
              "shard_file_identity_at_sha_verification": marks, "sources": {str(p): sha(p) for p in refs},
              "frozen_old_topology_raw": prior_raw, "device_tasks": ASSIGNMENT,
              "scope": "Frozen fitted 1.6124% BF16 checkpoint only. Use the original 14,256 full-choice common-base "
                       "questions, original native scorer and raw old 1.6124% same-topology reference. "
                       "This gate is separate from archived arithmetic; no candidate or baseline reselection."}
    with (REPORT / "protocol.lease").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if LOCK.exists():
            if transfer.READ(LOCK) != fixed:
                raise ValueError("The prospective utility comparison changed")
        else:
            verify(root / "model.safetensors", physical["model_sha256"])
            if previous.identity(root / "model.safetensors") != marks:
                raise ValueError("The fitted checkpoint changed while verifying it")
            write_json(LOCK, fixed)
    return fixed, before


def compare_same_topology(plan, before):
    rng = np.random.default_rng(plan["settings"]["seed"])
    tasks, distribution = {}, []
    archive, role = same_topology.RESULT, same_topology.trial.ROLE
    for task in previous.TASKS:
        a, fitted = previous.gate.checked_runs(plan, RESULT, transfer.ROLE, task)
        b, unfitted = previous.gate.checked_runs(before, archive, role, task)
        if (a["parameters"] != plan["count"] or b["parameters"] != plan["count"] or a["protocol"] != b["protocol"]
                or [(r["id"], r["label"]) for r in fitted] != [(r["id"], r["label"]) for r in unfitted]):
            raise ValueError("The same-topology control changed shape, inputs or scorer")
        x, y = (np.array([r["correct"] for r in data], dtype=np.int8) for data in (fitted, unfitted))
        draw = paired_accuracy(x, y, plan["settings"]["paired_bootstrap"], rng)
        distribution.append(draw)
        changed = [
            {"id": u["id"], "label": u["label"], "fitted_prediction": u["pred"], "unfitted_prediction": v["pred"],
             "fitted_correct": u["correct"], "unfitted_correct": v["correct"]}
            for u, v in zip(fitted, unfitted, strict=True) if u["pred"] != v["pred"]
        ]
        tasks[task] = previous.interval(draw, plan["gate"]["each_core_task_lower_pp"], float(100*(x-y).mean())) | {
            "questions": len(x), "fitted_accuracy_pct": float(100*x.mean()), "unfitted_accuracy_pct": float(100*y.mean()),
            "changed_predictions": len(changed), "gains": int((x>y).sum()), "losses": int((x<y).sum()),
            "changed": changed, "fitted_raw_sha256": sha(RESULT / task / transfer.ROLE / f"{task}.jsonl"),
            "unfitted_raw_sha256": sha(archive / task / role / f"{task}.jsonl")}
    macro = previous.interval(np.stack(distribution).mean(0), plan["gate"]["macro_accuracy_lower_pp"],
                              float(np.mean([a["delta_pp"] for a in tasks.values()])))
    write_json(REPORT / "paired_same_topology.json", {"protocol_sha256": sha(LOCK),
               "unfitted_protocol_sha256": sha(same_topology.LOCK), "by_task": tasks, "macro": macro})
    print({t: {k: v for k, v in r.items() if k != "changed"} for t, r in tasks.items()}, macro, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--device", choices=tuple(ASSIGNMENT), default="cuda:0")
    args = cli.parse_args()
    plan, before = freeze()
    with patch.multiple(previous, ROLE=transfer.ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: RESULT):
        if args.stage == "run":
            previous.run(plan, ASSIGNMENT[args.device], args.device)
        elif args.stage == "report":
            previous.report(plan)
        else:
            print(sha(LOCK), flush=True)
    if args.stage == "report":
        compare_same_topology(plan, before)
