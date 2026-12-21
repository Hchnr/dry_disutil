"""Compare the same reciprocal rule on its two evaluated native parents."""

from pathlib import Path

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import audit_olmo31_reciprocal_donor_transitions as former
from scripts import bench_olmo31_reciprocal_tf_opd_transfer as transfer
from scripts import bench_olmo31_tf_opd_formal_reference as reference
from scripts import report_olmo31_tf_opd_formal_reference as matching
from scripts.ifeval_run import sha, write_json
from scripts.report_math_code_channel_formal import paired


def report():
    a = former.freeze()
    b = transfer.formal_lock()
    c = transfer.original.read(reference.LOCK)
    for field in ("settings", "expected_ids", "prompt_sha256", "parameters", "bootstrap", "controls"):
        if a[field] != b[field] or b[field] != c[field]:
            raise ValueError(f"Formal records are not matched on {field}")
    expected = {(task, key) for task, ids in a["expected_ids"].items() for key in ids}
    raw_tf = reference.RUN / f"{reference.ROLE}.json"
    raw_transfer = transfer.RUN / f"{transfer.ROLE}.json"
    records = {
        "original_parent": former.collect(former.DONOR_RAW, former.donor.donor.RECEIPT, former.donor.LOCK, expected),
        "original_reciprocal": former.collect(former.NEW_RAW, former.candidate.CHECKPOINT, former.candidate.LOCK, expected),
        "tf_opd_parent": matching.index_scores(raw_tf, reference.LOCK, reference.RECEIPT, expected),
        "tf_opd_reciprocal": matching.index_scores(raw_transfer, transfer.LOCK, transfer.RECEIPT, expected),
    }
    summary = {}
    for mode in ("raw", "correct_eos"):
        values = {}
        for task, ids in a["expected_ids"].items():
            values[task] = np.array([
                [
                    row[task, key]["correct"] and (
                        task != "gsm8k" or mode == "raw" or row[task, key]["finish"] == "eos"
                    )
                    for key in ids
                ]
                for row in records.values()
            ], dtype=float)
        scores, draws = bootstrap(values, *a["bootstrap"])
        x, y = np.array([-1, 1, 0, 0]), np.array([0, 0, -1, 1])
        summary[mode] = {
            "counts": {task: dict(zip(records, map(int, v.sum(axis=1)), strict=True)) for task, v in values.items()},
            "original_surgery": {k: paired(x @ scores[k], x @ samples) for k, samples in draws.items()},
            "low_data_surgery": {k: paired(y @ scores[k], y @ samples) for k, samples in draws.items()},
            "original_minus_low_data_surgery": {
                k: paired((x - y) @ scores[k], (x - y) @ samples) for k, samples in draws.items()
            },
        }
    out = transfer.ROOT / "parent_interaction.json"
    paths = (
        Path(__file__), former.LOCK, former.DONOR_RAW, former.NEW_RAW, raw_tf, raw_transfer,
        transfer.SPEC, transfer.LOCK, reference.LOCK,
    )
    write_json(out, {
        "source_sha256": {str(p): sha(p) for p in paths},
        "scope": "Posthoc four-way pairing over the exact same 1483 original prompts. The same frozen BF16 gain rule "
                 "is applied once to each already-built native parent. The reported interaction is paired over items, "
                 "without a multiplicity correction or a cross-domain claim. Construction and gates are unchanged.",
        "results": summary,
    })
    print("aligned parent interaction", out, sha(out), flush=True)
    for mode, r in summary.items():
        print(mode, r["original_surgery"]["specialty"], r["low_data_surgery"]["specialty"],
              r["original_minus_low_data_surgery"]["specialty"], flush=True)


if __name__ == "__main__":
    report()
