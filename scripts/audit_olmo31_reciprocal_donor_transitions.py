"""Isolate the full-test effect of reciprocal gains against their exact native donor."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_donor_formal as donor
from scripts import prepare_olmo31_reciprocal_formal as candidate
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

LOCK = candidate.REPORT / "donor_transition_protocol.json"
OUTPUT = candidate.REPORT / "donor_transitions.json"
TASKS = ("gsm8k", "humaneval")
MODES = ("raw", "completed")
DONOR_RAW = donor.RUN / f"{donor.ROLE}.json"
NEW_RAW = candidate.RAW / f"{candidate.ROLE}.json"
DONOR_SCORES = donor.REPORT / "scores.json"


def freeze():
    names = ("settings", "expected_ids", "prompt_sha256", "parameters", "bootstrap", "controls")
    official, reference = candidate.read(candidate.LOCK), candidate.read(donor.LOCK)
    for name in names:
        if official[name] != reference[name]:
            raise ValueError(f"Donor and edited child do not share the official {name}")
    parent = candidate.read(candidate.CHECKPOINT)
    if parent["parent_weights_sha256"] != reference["candidates"][donor.ROLE]["weights_sha256"]:
        raise ValueError("The unedited reference is not the exact checkpoint used to build the candidate")
    sources = (candidate.LOCK, donor.LOCK, candidate.CHECKPOINT, donor.donor.RECEIPT, DONOR_SCORES,
               Path(__file__), Path("src/drydistill/generation_report.py"))
    body = {
        "sources": {str(file): sha(file) for file in sources},
        "donor_raw_sha256": candidate.read(DONOR_SCORES)["rows_sha256"],
        "mode": "Pre-score paired audit of the exact intervention parent. Group by actual native correctness and EOS; "
                "report mathematics, code, their original equal average, and paired length transitions. "
                "No change to the forward inputs, candidates, original gate, or which records are searched.",
    }
    if LOCK.is_file():
        if candidate.read(LOCK) != body:
            raise ValueError("Donor transition audit changed after freeze")
    else:
        write_json(LOCK, body)
    verify(DONOR_RAW, body["donor_raw_sha256"])
    return official


def collect(path, receipt, protocol, expected):
    output = candidate.read(path)
    verify(receipt, output["checkpoint_sha256"])
    verify(protocol, output["protocol_sha256"])
    if not all(output["verification"]["top1"]):
        raise ValueError("The original decoder guard was not satisfied")
    rows = {(r["task"], r["id"]): r for r in output["rows"]}
    if len(rows) != len(output["rows"]) or rows.keys() != expected:
        raise ValueError("The generated question sets differ")
    if any(
        len(row["generated"]) != row["total_new"] or (task == "gsm8k" and row["finish"] not in {"eos", "length"})
        for (task, _), row in rows.items()
    ):
        raise ValueError("Unexpected generated IDs or mathematical sort of termination")
    return rows


def math_status(row):
    return ("correct" if row["correct"] else "wrong") + "_" + row["finish"]


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def report():
    protocol = freeze()
    keys = protocol["expected_ids"]
    expected = {(task, id_) for task in TASKS for id_ in keys[task]}
    reference = collect(DONOR_RAW, donor.donor.RECEIPT, donor.LOCK, expected)
    edited = collect(NEW_RAW, candidate.CHECKPOINT, candidate.LOCK, expected)
    comparisons = {}
    for mode in MODES:
        scores = {
            task: np.array([
                [r[task, key]["correct"] and (task != "gsm8k" or mode == "raw" or r[task, key]["finish"] == "eos")
                 for key in keys[task]]
                for r in (reference, edited)
            ], dtype=float)
            for task in TASKS
        }
        means, draws = bootstrap(scores, *protocol["bootstrap"])
        comparisons[mode] = {
            "counts_donor_then_reciprocal": {task: [int(v) for v in values.sum(1)] for task, values in scores.items()},
            "reciprocal_minus_exact_donor": {
                key: paired(means[key][1] - means[key][0], draws[key][1] - draws[key][0])
                for key in (*TASKS, "specialty")
            },
        }
    phases = Counter()
    transition_ids = {}
    new_eos = []
    for id_ in keys["gsm8k"]:
        before, after = reference["gsm8k", id_], edited["gsm8k", id_]
        label = f"{math_status(before)}_to_{math_status(after)}"
        phases[label] += 1
        if math_status(before) != math_status(after):
            transition_ids.setdefault(label, []).append(id_)
        if math_status(after) == "correct_eos" and math_status(before) != "correct_eos":
            new_eos.append({
                "id": id_, "donor_state": math_status(before), "donor_tokens": before["total_new"],
                "reciprocal_tokens": after["total_new"], "common_prefix": common_prefix(before["generated"], after["generated"]),
            })
    code = Counter(
        f"{int(bool(reference['humaneval', i]['correct']))}_to_{int(bool(edited['humaneval', i]['correct']))}"
        for i in keys["humaneval"]
    )
    result = {
        "protocol_sha256": sha(LOCK), "candidate_raw_sha256": sha(NEW_RAW),
        "donor_raw_sha256": sha(DONOR_RAW), "formal_comparison": comparisons,
        "math_transition_counts": dict(sorted(phases.items())), "math_transition_ids": transition_ids,
        "code_transition_counts": dict(sorted(code.items())), "math_new_natural_completions": new_eos,
        "mean_generated_math_tokens": {
            label: float(np.mean([rows["gsm8k", key]["total_new"] for key in keys["gsm8k"]]))
            for label, rows in (("donor", reference), ("reciprocal", edited))
        },
    }
    write_json(OUTPUT, result)
    print("written aligned exact-parent audit", sha(OUTPUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report"))
    args = parser.parse_args()
    (freeze if args.action == "freeze" else report)()
