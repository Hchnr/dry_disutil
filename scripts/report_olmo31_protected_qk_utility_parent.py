"""Pair the completed common-task recordings against the exact full fused parent."""

from pathlib import Path

import numpy as np

from drydistill.eval_report import paired_accuracy
from scripts import eval_olmo31_uniform_protected_qk as compact
from scripts.ifeval_run import sha, verify, write_json
from scripts.score_olmo31_donor_utility import gate, interval


def report():
    parent_name = "uniform_reciprocal"
    parent_report = compact.existing.REPORT / "common" / parent_name
    parent_lock = parent_report / "protocol.json"
    parent = compact.read(parent_lock)
    student = compact.freeze_utility()
    for key in ("datasets", "scorer", "settings", "gate", "reference_outputs"):
        if parent[key] != student[key]:
            raise ValueError(f"Incompatible utility protocol {key}")
    weights = compact.read(compact.BUILD)
    if (parent["checkpoint_sha256"] != weights["fused_source_sha256"] or
            student["checkpoint_sha256"] != weights["weights_sha256"]):
        raise ValueError("Utility artifacts differ from the exact source and compressed child")
    parent_decision_path = parent_report / "decision.json"
    student_decision_path = compact.UTILITY / "decision.json"
    inputs = {
        "parent": (parent, parent_name, parent_lock, parent_decision_path,
                   Path(parent["model_paths"][parent_name]).parent / "common_scores" / parent_name),
        "compact": (student, compact.NAME, compact.UTILITY_LOCK, student_decision_path, compact.RAW / "utility"),
    }
    for protocol, _, lock, decision_path, _ in inputs.values():
        decision = compact.read(decision_path)
        verify(lock, decision["protocol_sha256"])
        if decision["checkpoint_sha256"] != protocol["checkpoint_sha256"]:
            raise ValueError("Decision checkpoint mismatch")
    seed = student["settings"]["seed"]
    rng = np.random.default_rng(seed)
    reps = student["settings"]["paired_bootstrap"]
    result, draws, files = {}, [], {}
    for task in student["datasets"]:
        records, hashes, metas = {}, {}, {}
        for key, (protocol, name, _, decision_path, root) in inputs.items():
            meta, rows = gate.checked_runs(protocol, root, name, task)
            proof = compact.read(decision_path)["raw_sha256"][task]
            raw = root / task / name / f"{task}.jsonl"
            verify(raw, proof[name])
            verify(root / task / name / "collected.json", proof["candidate_metadata"])
            records[key], hashes[key], metas[key] = rows, proof[name], meta
        a, b = records["compact"], records["parent"]
        if (metas["compact"]["protocol"] != metas["parent"]["protocol"] or
                [(r["id"], r["label"]) for r in a] != [(r["id"], r["label"]) for r in b]):
            raise ValueError(f"Unpaired model outputs for {task}")
        x, y = (np.array([r["correct"] for r in rows], dtype=np.int8) for rows in (a, b))
        dist = paired_accuracy(x, y, reps, rng)
        item = interval(dist, student["gate"]["each_core_task_lower_pp"], 100 * (x-y).mean())
        del item["gate"]
        result[task] = item | {"compact_correct": int(x.sum()), "parent_correct": int(y.sum()), "count": len(x)}
        draws.append(dist)
        files[task] = hashes
    result["macro"] = interval(np.stack(draws).mean(0), student["gate"]["macro_accuracy_lower_pp"],
                               np.mean([r["delta_pp"] for r in result.values()]))
    del result["macro"]["gate"]
    receipt = {"scope": "Descriptive comparison with the exact full fused source, paired after the original public gate.",
               "protocol_sha256": {key: sha(arm[2]) for key, arm in inputs.items()},
               "decision_sha256": {key: sha(arm[3]) for key, arm in inputs.items()}, "raw_sha256": files,
               "results": result}
    write_json(compact.UTILITY / "vs_full_fused.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    report()
