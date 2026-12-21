"""Summarize upstream calibration diagnostics and the paired instruction upper bounds."""

import json

import numpy as np

from scripts.ifeval_anchor_layer_rope import LOCK as OLD_LOCK
from scripts.ifeval_anchor_layer_rope import aliases
from scripts.ifeval_fusion_scores import item_report
from scripts.ifeval_run import REPORTS, sha, write_json, write_table
from scripts.ifeval_upstream_format import ARTIFACTS, DECISION, OLD_ROOT, PLAN, ROOT, load_capture, read_json
from scripts.report_ifeval_anchor_layer_rope import decision, paired_summary
from scripts.report_ifeval_output_layer_rope import coding_scores, instruction_scores

STEM = "ifeval_upstream_format"


def transfer_bounds(plan, names, instruction):
    code = instruction[names.index(plan["anchor"])].astype(bool)
    teacher = instruction[names.index(plan["donor"])].astype(bool)
    available = ~code & teacher
    outside = ~code & ~teacher
    rng = np.random.default_rng(plan["bootstrap_seed"])
    ids = rng.integers(len(code), size=(plan["bootstrap_reps"], len(code)))
    rows = []
    for name in plan["candidates"]:
        current = instruction[names.index(name)].astype(bool)
        delta = current.astype(np.int8) - code.astype(np.int8)
        draws = 100 * delta[ids].mean(axis=1)
        rows.append(
            {
                "model": name,
                "items": len(code),
                "code_correct": int(code.sum()),
                "if_correct": int(teacher.sum()),
                "candidate_correct": int(current.sum()),
                "if_correct_code_wrong": int(available.sum()),
                "recovered_if_only": int((available & current).sum()),
                "lost_code_correct": int((code & ~current).sum()),
                "correct_outside_teacher_union": int((outside & current).sum()),
                "gain_vs_code_pp": 100 * delta.mean(),
                "one_sided_95_upper_pp": np.percentile(draws, 95),
                "familywise_95_upper_pp": np.percentile(draws, 100 * (1 - 0.05 / len(plan["candidates"]))),
            }
        )
    return rows


def main():
    plan = read_json(PLAN)
    measured_tokens, _ = load_capture(plan)
    receipts = {
        teacher: read_json(ROOT / f"calibration_{teacher}.json")
        for teacher in (plan["anchor"], plan["donor"])
    }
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
    if {task: matrix.shape[1] for task, matrix in score.items()} != plan["diagnostics"]:
        raise ValueError("upstream diagnostics differ from the frozen task sizes")
    paired = paired_summary(names, score, plan)
    shuffle = candidates[-1]
    paired.extend(
        row
        for row in paired_summary(names, score, {**plan, "diagnostic_control": shuffle})
        if row["reference"] == shuffle
    )
    write_table(REPORTS / (STEM + "_paired.csv"), paired)
    write_table(REPORTS / (STEM + "_ifeval_per_item.csv"), items)
    write_table(
        REPORTS / (STEM + "_coding_per_item.csv"), item_report(refs, OLD_ROOT) + item_report(candidates, ROOT)
    )
    bounds = transfer_bounds(plan, names, score["ifeval_direct"])
    write_table(REPORTS / (STEM + "_transfer_bounds.csv"), bounds)
    floors, considered, selected = decision(names, score, paired, plan)
    actual = {
        "plan_sha256": sha(PLAN),
        "paired_score_sha256": sha(REPORTS / (STEM + "_paired.csv")),
        "calibration_input_tokens": measured_tokens,
        "calibration_per_teacher": receipts,
        "minimum_correct_by_task": floors,
        "diagnostic_counts": {
            name: {task: int(matrix[i].sum()) for task, matrix in score.items()}
            for i, name in enumerate(names)
        },
        "evaluated_candidates": considered,
        "selected": selected,
    }
    if DECISION.exists() and read_json(DECISION) != actual:
        raise ValueError("the frozen upstream-calibration verdict would change")
    write_json(DECISION, actual)
    print(json.dumps(actual, indent=2), flush=True)


if __name__ == "__main__":
    main()
