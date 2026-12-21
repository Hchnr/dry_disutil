"""Apply the original development thresholds to the sparse calibrated candidates."""

import json

import numpy as np

from scripts.ifeval_anchor_layer_rope import LOCK as OLD_LOCK
from scripts.ifeval_anchor_layer_rope import aliases
from scripts.ifeval_format_calibration import (
    ARTIFACTS,
    DECISION,
    OLD_ROOT,
    PLAN,
    ROOT,
    read_json,
    verify_lock,
)
from scripts.ifeval_fusion_scores import item_report
from scripts.ifeval_run import REPORTS, sha, write_json, write_table
from scripts.report_ifeval_anchor_layer_rope import decision, paired_summary
from scripts.report_ifeval_output_layer_rope import coding_scores, instruction_scores

STEM = "ifeval_format_calibration"


def main():
    plan = read_json(PLAN)
    lock = verify_lock(plan)
    refs, candidates = aliases(plan), plan["candidates"]
    old, new = (coding_scores(plan, reference, workspace=ROOT) for reference in (True, False))
    names = [*refs, *candidates]
    score = {task: np.concatenate([old[task], new[task]], axis=0) for task in old}
    score["ifeval_direct"], items = instruction_scores(
        plan,
        names,
        read_json(OLD_LOCK),
        workspace=ROOT,
        artifacts=ARTIFACTS,
    )
    if {task: v.shape[1] for task, v in score.items()} != plan["diagnostics"]:
        raise ValueError("format calibration diagnostic sizes differ from the frozen rule")
    paired = paired_summary(names, score, plan)
    write_table(REPORTS / (STEM + "_paired.csv"), paired)
    write_table(REPORTS / (STEM + "_ifeval_per_item.csv"), items)
    write_table(
        REPORTS / (STEM + "_coding_per_item.csv"), item_report(refs, OLD_ROOT) + item_report(candidates, ROOT)
    )
    floors, considered, selected = decision(names, score, paired, plan)
    actual = {
        "plan_sha256": sha(PLAN),
        "paired_score_sha256": sha(REPORTS / (STEM + "_paired.csv")),
        "calibration_input_tokens": lock["token_count_total"],
        "minimum_correct_by_task": floors,
        "diagnostic_counts": {
            name: {task: int(matrix[i].sum()) for task, matrix in score.items()}
            for i, name in enumerate(names)
        },
        "evaluated_candidates": considered,
        "selected": selected,
    }
    if DECISION.exists() and read_json(DECISION) != actual:
        raise ValueError("the frozen format-calibration verdict would change")
    write_json(DECISION, actual)
    print(json.dumps(actual, indent=2), flush=True)


if __name__ == "__main__":
    main()
