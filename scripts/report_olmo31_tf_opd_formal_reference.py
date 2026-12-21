"""Compare the equal-size reciprocal and TF-OPD checkpoints on identical native records."""

import argparse
from pathlib import Path

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import bench_olmo31_tf_opd_formal_reference as reference
from scripts import prepare_olmo31_reciprocal_formal as local
from scripts.ifeval_run import sha, verify, write_json

LOCK = reference.REPORT / "comparison_protocol.json"
SCORES = reference.REPORT / "comparison.json"
TASKS = ("gsm8k", "humaneval")
MODES = ("raw", "correct_eos")


def freeze():
    for protocol in (reference.LOCK, local.LOCK):
        if not protocol.is_file():
            raise FileNotFoundError(protocol)
    tests = {method: local.read(spec) for method, spec in (("tf_opd", reference.LOCK), ("reciprocal", local.LOCK))}
    for key in ("settings", "expected_ids", "prompt_sha256", "parameters", "bootstrap", "controls"):
        if tests["tf_opd"][key] != tests["reciprocal"][key]:
            raise ValueError(f"Official specialty protocols differ at {key}")
    if {task: len(ids) for task, ids in tests["reciprocal"]["expected_ids"].items()} != {"gsm8k": 1319, "humaneval": 164}:
        raise ValueError("Full dataset counts differ from the project task definitions")
    content = {
        "sources": {str(p): sha(p) for p in (
            reference.LOCK, local.LOCK, reference.RECEIPT, local.CHECKPOINT, Path(__file__),
            Path("src/drydistill/generation_report.py"), Path("src/drydistill/generation.py"),
        )},
        "modes": {
            "raw": "Original correct numeric label and executed HumanEval, each weighted by one-half.",
            "correct_eos": "Require actual EOS in addition to the correct math number. The code score is unchanged.",
        },
        "scope": "Direct paired supplemental comparison to the local ten-trajectory TF-OPD reference. "
                 "The original strongest-teacher and independent common-utility gates keep their own protocols.",
    }
    if LOCK.is_file() and local.read(LOCK) != content:
        raise ValueError("The fixed scoring protocol changed")
    if not LOCK.is_file():
        write_json(LOCK, content)
    return tests


def index_scores(raw, protocol, artifact, expected):
    result = local.read(raw)
    verify(protocol, result["protocol_sha256"])
    verify(artifact, result["checkpoint_sha256"])
    if not all(result["verification"]["top1"]):
        raise ValueError("Unexpected decoder preflight")
    rows = {(row["task"], row["id"]): row for row in result["rows"]}
    if len(rows) != len(result["rows"]) or rows.keys() != expected:
        raise ValueError("Incomplete or duplicate native result set")
    return rows


def report():
    plans = freeze()
    official = plans["reciprocal"]
    keys = official["expected_ids"]
    expected = {(task, id_) for task in TASKS for id_ in keys[task]}
    raw = (local.RAW / f"{local.ROLE}.json", reference.RUN / f"{reference.ROLE}.json")
    pairs = (
        index_scores(raw[0], local.LOCK, local.CHECKPOINT, expected),
        index_scores(raw[1], reference.LOCK, reference.RECEIPT, expected),
    )
    results = {}
    for mode in MODES:
        scores = {
            task: np.array([
                [
                    row[task, id_]["correct"]
                    and (task != "gsm8k" or mode == "raw" or row[task, id_]["finish"] == "eos")
                    for id_ in keys[task]
                ]
                for row in pairs
            ], dtype=float)
            for task in TASKS
        }
        point, draws = bootstrap(scores, *official["bootstrap"])
        comparison = {}
        for name in (*TASKS, "specialty"):
            comparison[name] = {
                "reciprocal_percent": point[name][0], "tf_opd_percent": point[name][1],
                "reciprocal_minus_tf_opd_pp": point[name][0] - point[name][1],
                "paired_95_pp": np.quantile(draws[name][0] - draws[name][1], [0.025, 0.975]).tolist(),
            }
        comparison["correct_counts"] = {task: [int(v) for v in scores[task].sum(axis=1)] for task in TASKS}
        results[mode] = comparison
    write_json(SCORES, {
        "score_protocol_sha256": sha(LOCK), "raw_sha256": {str(p): sha(p) for p in raw}, "results": results,
    })
    print("sealed paired specialty comparison", SCORES, sha(SCORES), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "report"))
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        report()
