"""Seal the reciprocal checkpoint against the pinned original specialty case records."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_donor_formal as original
from scripts import prepare_olmo31_reciprocal_formal as variant
from scripts.ifeval_run import sha, verify, write_json

LOCK = variant.REPORT / "score_protocol.json"
RAW = variant.RAW / f"{variant.ROLE}.json"
SCORES = variant.REPORT / "scores.json"
read = variant.read


def freeze():
    formal = variant.freeze()
    if LOCK.exists():
        pinned = read(LOCK)
        for path, checksum in pinned["source_files"].items():
            verify(Path(path), checksum)
        for paths in pinned["teacher_controls"].values():
            for path, checksum in paths.items():
                verify(Path(path), checksum)
        return pinned
    roles = formal["controls"]
    if set(roles) != {"math", "code31"}:
        raise ValueError("The original full OLMo3.1 control roles changed")
    counts = {task: len(ids) for task, ids in formal["expected_ids"].items()}
    if counts != {"gsm8k": 1319, "humaneval": 164}:
        raise ValueError("The original specialty case counts changed")
    source_files = {str(f): sha(f) for f in (
        Path(__file__), variant.LOCK, variant.CHECKPOINT, Path(original.__file__),
        Path("src/drydistill/generation_report.py"),
        Path("scripts/report_math_code_channel_formal.py"),
    )}
    pinned = {
        "source_files": source_files,
        "formal_runner_sha256": sha(variant.LOCK),
        "checkpoint_receipt_sha256": sha(variant.CHECKPOINT),
        "candidate_weights_sha256": formal["candidates"][variant.ROLE]["weights_sha256"],
        "teacher_controls": roles,
        "task_counts": counts,
        "bootstrap": formal["bootstrap"],
        "metrics": {
            "raw": "Original GSM8K numeric correctness and HumanEval execution. Each task receives half weight.",
            "completed": "Original mathematical completion check requires a correct number and finish != length. "
                         "HumanEval execution remains the code endpoint.",
            "strongest": "Maximum of the two independently paired teacher scores within each bootstrap resample "
                         "and for each observed point estimate.",
        },
    }
    for files in roles.values():
        for path, checksum in files.items():
            verify(Path(path), checksum)
    write_json(LOCK, pinned)
    print("pinned exact specialty comparison", sha(LOCK), flush=True)
    return pinned


def report():
    pinned = freeze()
    if not RAW.exists():
        raise FileNotFoundError(f"Official native generation is pending: {RAW}")
    recorded = read(RAW)
    verify(variant.LOCK, recorded["protocol_sha256"])
    verify(variant.CHECKPOINT, recorded["checkpoint_sha256"])
    official = read(variant.LOCK)
    expected = {(task, i) for task, ids in official["expected_ids"].items() for i in ids}
    if {(row["task"], row["id"]) for row in recorded["rows"]} != expected or len(recorded["rows"]) != len(expected):
        raise ValueError("Official candidate case coverage is missing, duplicated or altered")
    if not all(recorded["verification"]["top1"]):
        raise ValueError("Official native decoder preflight did not pass")
    for finish_row in recorded["rows"]:
        if finish_row["task"] == "gsm8k" and finish_row["finish"] not in ("eos", "length"):
            raise ValueError("Unexpected mathematical stopping reason in native formal outputs")
    with patch.multiple(original, REPORT=variant.REPORT, LOCK=variant.LOCK, RUN=variant.RAW,
                        ROLE=variant.ROLE, freeze=lambda: official), patch.object(original.donor, "RECEIPT", variant.CHECKPOINT):
        original.report()
    out = read(SCORES)
    verify(RAW, out["rows_sha256"])
    verify(variant.LOCK, out["protocol_sha256"])
    finish = {}
    controls = {
        role: [json.loads(line) for line in next(Path(p) for p in files if p.endswith("formal.jsonl")).read_text().splitlines()]
        for role, files in pinned["teacher_controls"].items()
    }
    for role, rows in (controls | {variant.ROLE: recorded["rows"]}).items():
        math = [x for x in rows if x["task"] == "gsm8k"]
        counts = {
            "eos": sum(x["finish"] == "eos" for x in math),
            "length": sum(x["finish"] == "length" for x in math),
            "correct_eos": sum(x["correct"] and x["finish"] == "eos" for x in math),
            "correct_length": sum(x["correct"] and x["finish"] == "length" for x in math),
        }
        finish[role] = counts
    write_json(variant.REPORT / "comparison_receipt.json", {
        "score_protocol_sha256": sha(LOCK),
        "formal_protocol_sha256": sha(variant.LOCK),
        "raw_candidate_sha256": sha(RAW),
        "official_scores_sha256": sha(SCORES),
        "candidate_weights_sha256": pinned["candidate_weights_sha256"],
        "elapsed_candidate_seconds": recorded["seconds"],
        "math_finish": finish,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "report"))
    args = parser.parse_args()
    {"freeze": freeze, "report": report}[args.stage]()
