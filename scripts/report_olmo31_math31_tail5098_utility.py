"""Summarize just one existing factorial utility arm against two paired archives."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.eval_report import paired_accuracy
from scripts import eval_olmo31_body_head_factorial_utility as evaluation
from scripts import export_olmo31_math31_tail5098 as physical
from scripts import score_olmo31_margin_transport_larger_utility as archive
from scripts.ifeval_run import sha, verify

REPORT = physical.REPORT / "original_utility"
LOCK = REPORT / "protocol.json"
CELL = evaluation.factorial.cell(evaluation.factorial.HIGH, "margin")
ROLE = evaluation.alias(CELL)
REUSE = evaluation.runner
READ = archive.READ
TASK_COUNTS = {"piqa": 1838, "arc_easy": 2376, "hellaswag": 10042}
COUNT, OLD_COUNT = 6_925_971_456, 7_180_337_152
PHYSICAL_RECEIPT = "a4daface8a6ddd9a2f3d05c049f45ff0e1c73cac264fe09062e85e319c1cd886"
MATH_SHARD = "bfd4ec72469c0a35df09faaa36aed607ea0656b34de6290821730c82d1cfde4b"
HEAD = "7d8791c8a0cd01c9c263b42a1f5188a01fa3d05c69de20c36d97e3a3ee3a4646"


def freeze():
    stage = evaluation.freeze()
    if evaluation.checked_new(stage, CELL) != ROLE:
        raise ValueError("The confirmed factorial score alias differs")
    original = REUSE.freeze()
    old = READ(archive.LOCK)
    archive_report = archive.REPORT / "scores.json"
    summary = READ(archive_report)
    verify(archive.LOCK, summary["protocol_sha256"])
    verify(physical.RECEIPT, PHYSICAL_RECEIPT)
    receipt = READ(physical.RECEIPT)
    verify(physical.LOCK, receipt["protocol_sha256"])
    spec = receipt["models"][physical.MARGIN]
    earlier = READ(archive.MATERIAL / "checkpoints.json")
    audit_path = archive.MATERIAL / "physical_audit.json"
    verify(audit_path, earlier["physical_audit_sha256"])
    audit = READ(audit_path)
    scorer_keys = ("datasets", "scorer", "settings", "gate")
    model = physical.MODEL
    volume = Path(stage["frozen_files"][ROLE][model]["path"])
    if (
        any(stage[key] != original[key] or stage[key] != old[key] for key in scorer_keys)
        or old["reference_outputs"] != original["reference_outputs"]
        or stage["parameters"][ROLE] != spec["parameters"]
        or spec["parameters"] != COUNT
        or stage["model_paths"][ROLE] != spec["path"]
        or spec["shards"] != {model: MATH_SHARD}
        or stage["frozen_files"][ROLE][model]["sha256"] != MATH_SHARD
        or spec["full_head_sha256"] != HEAD
        or not spec["native_cpu_reload"]
        or not spec["standalone"]
        or audit["matched_full_projected_head_sha256"] != HEAD
        or earlier["models"][archive.ROLE]["shards"] != {model: old["physical_model_sha256"]}
        or earlier["models"][archive.ROLE]["path"] != old["model_paths"][archive.ROLE]
        or old["count"] != OLD_COUNT
        or summary["physical_parameters"] != OLD_COUNT
        or summary["questions"] != sum(TASK_COUNTS.values())
    ):
        raise ValueError("The published Math3.1 role, same-head archive or original scorer differs")
    references = {}
    for task in REUSE.TASKS:
        path = archive.WORK / task / archive.ROLE
        raw = path / f"{task}.jsonl"
        expected = summary["results"][task]["raw_sha256"]
        verify(raw, expected)
        meta, rows = REUSE.gate.checked_runs(old, archive.WORK, archive.ROLE, task)
        if len(rows) != TASK_COUNTS[task] or meta["parameters"] != OLD_COUNT:
            raise ValueError(f"Unexpected archived underlying records for {task}")
        references[str(raw)] = expected
        references[str(path / "collected.json")] = sha(path / "collected.json")
    picked = {
        key: stage[key] for key in ("model_paths", "frozen_files", "datasets", "scorer", "settings", "gate")
    }
    neighbors = (
        Path(__file__),
        evaluation.LOCK,
        REUSE.LOCK,
        archive.LOCK,
        archive_report,
        physical.RECEIPT,
        physical.LOCK,
        audit_path,
    )
    fixed = picked | {
        "count": COUNT,
        "role": ROLE,
        "source_replay_cell": CELL,
        "reference_outputs": original["reference_outputs"],
        "archived_1_612_reference_outputs": references,
        "original_common_macro_gate": True,
        "full_head_sha256": HEAD,
        "physical_model_sha256": MATH_SHARD,
        "shard_identity": stage["shard_identities"][ROLE],
        "sources": {str(path): sha(path) for path in neighbors},
        "scope": "Report the single already frozen Math3.1 5.098% margin choice-scoring cell. Use the original "
        "dense common-base comparator for the gate, plus the archived 1.612% exact same-output-head "
        "arm for a descriptive paired comparison. No additional scoring or model selection.",
    }
    if not LOCK.exists():
        verify(volume, MATH_SHARD)
        if REUSE.identity(volume) != fixed["shard_identity"]:
            raise ValueError("The exact native artifact changed during verification")
    evaluation.factorial.write_once(LOCK, fixed)
    return fixed, old


def compare_archive(plan, old):
    rng = np.random.default_rng(plan["settings"]["seed"])
    tasks, draws = {}, []
    for task in REUSE.TASKS:
        candidate, observed = REUSE.gate.checked_runs(plan, evaluation.WORK, ROLE, task)
        previous, baseline = REUSE.gate.checked_runs(old, archive.WORK, archive.ROLE, task)
        if (
            candidate["parameters"] != COUNT
            or previous["parameters"] != OLD_COUNT
            or candidate["protocol"] != previous["protocol"]
            or candidate["data"] != previous["data"]
            or len(observed) != TASK_COUNTS[task]
            or [(r["id"], r["label"]) for r in observed] != [(r["id"], r["label"]) for r in baseline]
        ):
            raise ValueError("Paired native score data, role counts or choice scorer changed")
        x, y = (np.asarray([r["correct"] for r in rows], dtype=np.int8) for rows in (observed, baseline))
        sampled = paired_accuracy(x, y, plan["settings"]["paired_bootstrap"], rng)
        draws.append(sampled)
        changed = [
            {
                "id": a["id"],
                "label": a["label"],
                "candidate_pred": a["pred"],
                "archived_pred": b["pred"],
                "candidate_correct": a["correct"],
                "archived_correct": b["correct"],
            }
            for a, b in zip(observed, baseline, strict=True)
            if a["pred"] != b["pred"]
        ]
        tasks[task] = {
            "n": len(x),
            "correct": int(x.sum()),
            "archived_correct": int(y.sum()),
            "delta_pp": float(np.mean(x - y) * 100),
            "ci95_pp": np.quantile(sampled, [0.025, 0.975]).tolist(),
            "gains": int((x > y).sum()),
            "losses": int((x < y).sum()),
            "changed_predictions": len(changed),
            "changed": changed,
            "raw_candidate_sha256": sha(evaluation.WORK / task / ROLE / f"{task}.jsonl"),
            "raw_archive_sha256": sha(archive.WORK / task / archive.ROLE / f"{task}.jsonl"),
        }
    macro = {
        "delta_pp": float(np.mean([v["delta_pp"] for v in tasks.values()])),
        "ci95_pp": np.quantile(np.stack(draws).mean(0), [0.025, 0.975]).tolist(),
    }
    evaluation.factorial.write_once(
        REPORT / "paired_archived_margin_1612.json",
        {
            "protocol_sha256": sha(LOCK),
            "archived_protocol_sha256": sha(archive.LOCK),
            "parameters": COUNT,
            "archived_parameters": OLD_COUNT,
            "tasks": tasks,
            "macro": macro,
        },
    )
    print("Paired to archived 1.612% Math3.1 margin", macro, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "report"))
    args = cli.parse_args()
    plan, old = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), ROLE, MATH_SHARD, HEAD, flush=True)
    else:
        with patch.multiple(
            REUSE, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: evaluation.WORK
        ):
            REUSE.report(plan)
        compare_archive(plan, old)
