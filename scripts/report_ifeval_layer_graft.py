"""Report frozen discrete-layer graft diagnostics and paired instruction transfer."""

from collections import defaultdict

import numpy as np

from scripts.ifeval_anchor_layer_rope import LOCK as OLD_LOCK
from scripts.ifeval_anchor_layer_rope import aliases
from scripts.ifeval_fusion_scores import item_report
from scripts.ifeval_layer_graft import (
    ARTIFACTS,
    CALIBRATION,
    GEOMETRY,
    OLD_ROOT,
    PLAN,
    ROOT,
    read_json,
    verify_lock,
)
from scripts.ifeval_run import REPORTS, sha, verify, write_json, write_table
from scripts.report_ifeval_anchor_layer_rope import decision, paired_summary
from scripts.report_ifeval_output_layer_rope import coding_scores, instruction_scores
from scripts.report_ifeval_upstream_format import transfer_bounds

STEM = "ifeval_layer_graft"


def summarize_decode(plan, coding):
    groups = defaultdict(list)
    for row in coding:
        groups[row["model"], row["task"]].append(row)
    summaries = [
        {
            "model": model,
            "task": task,
            "correct": sum(row["correct"] for row in rows),
            "median_generated_tokens": float(np.median([row["tokens"] for row in rows])),
            "length_limit": sum(row["finish"] == "length" for row in rows),
            "at_most_eight_generated_tokens": sum(row["tokens"] <= 8 for row in rows),
        }
        for (model, task), rows in groups.items()
    ]
    model, spread = plan["candidates"]
    chosen = {row["id"]: row for row in groups[model, "gsm_diag"]}
    paired = []
    for reference in (plan["anchor"], spread):
        control = groups[reference, "gsm_diag"]
        pairs = [(before, chosen[before["id"]]) for before in control]
        lost = [(before, after) for before, after in pairs if before["correct"] and not after["correct"]]
        gained = [(before, after) for before, after in pairs if not before["correct"] and after["correct"]]
        both_eos = [
            (before, after) for before, after in pairs if before["finish"] == after["finish"] == "eos"
        ]
        paired.append(
            {
                "reference": reference,
                "candidate": model,
                "prompt_pairs": len(pairs),
                "candidate_shorter": sum(after["tokens"] < before["tokens"] for before, after in pairs),
                "lost_correct": len(lost),
                "lost_with_four_token_marked_answer": sum(
                    row["tokens"] == 4 and row["marked_math_answer"] for _, row in lost
                ),
                "gained_correct": len(gained),
                "gained_from_reference_truncated_without_marker": sum(
                    row["finish"] == "length" and not row["marked_math_answer"] for row, _ in gained
                ),
                "both_eos": len(both_eos),
                "reference_correct_in_both_eos": sum(row["correct"] for row, _ in both_eos),
                "candidate_correct_in_both_eos": sum(row["correct"] for _, row in both_eos),
            }
        )
    return summaries, paired


def main():
    plan = read_json(PLAN)
    lock = verify_lock(plan)
    calibration = read_json(CALIBRATION)
    verify(GEOMETRY, calibration["geometry_sha256"])
    expected_tokens = lock["input_tokens_per_model"] * (2 + 2 * len(read_json(GEOMETRY)["pairs"]))
    if calibration["actual_input_tokens"] != expected_tokens or expected_tokens > lock["input_tokens_total"]:
        raise ValueError("mismatched calibration token receipt")
    refs, candidates = aliases(plan), plan["candidates"]
    old, new = (coding_scores(plan, reference, workspace=ROOT) for reference in (True, False))
    names = [*refs, *candidates]
    scores = {task: np.concatenate([old[task], new[task]], axis=0) for task in old}
    scores["ifeval_direct"], rows = instruction_scores(
        plan, names, read_json(OLD_LOCK), workspace=ROOT, artifacts=ARTIFACTS
    )
    if {name: values.shape for name, values in scores.items()} != {
        name: (len(names), length) for name, length in plan["diagnostics"].items()
    }:
        raise ValueError("discrete graft diagnostics differ from the frozen splits")
    paired = paired_summary(names, scores, plan)
    write_table(REPORTS / (STEM + "_paired.csv"), paired)
    write_table(REPORTS / (STEM + "_ifeval_per_item.csv"), rows)
    coding = item_report(refs, OLD_ROOT) + item_report(candidates, ROOT)
    write_table(REPORTS / (STEM + "_coding_per_item.csv"), coding)
    decode, gsm_migration = summarize_decode(plan, coding)
    write_table(REPORTS / (STEM + "_decode.csv"), decode)
    write_table(REPORTS / (STEM + "_gsm_decode_pairs.csv"), gsm_migration)
    write_table(
        REPORTS / (STEM + "_transfer_bounds.csv"), transfer_bounds(plan, names, scores["ifeval_direct"])
    )
    floors, considered, selected = decision(names, scores, paired, plan)
    outcome = {
        "calibration_sha256": sha(CALIBRATION),
        "diagnostic_paired_sha256": sha(REPORTS / (STEM + "_paired.csv")),
        "actual_calibration_input_tokens": calibration["actual_input_tokens"],
        "minimum_correct_by_task": floors,
        "diagnostic_counts": {
            name: {task: int(matrix[i].sum()) for task, matrix in scores.items()}
            for i, name in enumerate(names)
        },
        "evaluated_candidates": considered,
        "selected_for_holdout": selected,
    }
    path = REPORTS / (STEM + "_decision.json")
    if path.exists() and read_json(path) != outcome:
        raise ValueError("the previously sealed graft decision would change")
    write_json(path, outcome)
    print(outcome, flush=True)


if __name__ == "__main__":
    main()
