"""Report the frozen diagnostic gate for the attention-plus-quarter-FFN graft."""

import numpy as np

from scripts.ifeval_anchor_layer_rope import LOCK as OLD_LOCK
from scripts.ifeval_anchor_layer_rope import ROOT as OLD_ROOT
from scripts.ifeval_anchor_layer_rope import aliases
from scripts.ifeval_fusion_scores import item_report
from scripts.ifeval_layer_intermediate import (
    ARTIFACTS,
    DECISION,
    ENERGY,
    LOCK,
    PLAN,
    ROOT,
    read_json,
    verify_lock,
)
from scripts.ifeval_run import REPORTS, sha, verify, write_json, write_table
from scripts.report_ifeval_anchor_layer_rope import decision, paired_summary
from scripts.report_ifeval_layer_branch_graft import summarize_instruction
from scripts.report_ifeval_layer_graft import summarize_decode
from scripts.report_ifeval_output_layer_rope import coding_scores, instruction_scores
from scripts.report_ifeval_upstream_format import transfer_bounds

STEM = "ifeval_layer_intermediate"


def report(plan, model, attention, experiment, comparison=None, *, calibration_budget=0):
    stem, lock_path, energy_path, decision_path, workspace, artifacts = experiment
    energy = read_json(energy_path)
    verify(lock_path, energy["lock_sha256"])
    whole = plan["whole_layer_reference"]
    manifest = read_json(artifacts / model / "fusion.json")
    verify(energy_path, manifest["branch_energy_sha256"])
    tokens = energy["calibration_input_tokens"]
    if (
        not 0 <= tokens <= calibration_budget
        or manifest["calibration_input_tokens"] != tokens
        or manifest["total_parameters"] != 7_298_011_136
    ):
        raise ValueError("the graft changed the calibration budget or parameter count")
    donor_names = aliases(plan)
    graft_names = [whole, attention, model] if comparison is None else [whole, attention, comparison, model]
    evaluation = {**plan, "candidates": graft_names}
    old = coding_scores(evaluation, True, workspace=workspace)
    new = coding_scores(evaluation, False, workspace=workspace)
    names = [*donor_names, *graft_names]
    score = {task: np.concatenate([old[task], new[task]], axis=0) for task in old}
    score["ifeval_direct"], items = instruction_scores(
        evaluation, names, read_json(OLD_LOCK), workspace=workspace, artifacts=artifacts
    )
    if {task: matrix.shape for task, matrix in score.items()} != {
        task: (len(names), count) for task, count in plan["diagnostics"].items()
    }:
        raise ValueError("the intermediate graft changed the fixed diagnostic cohort")
    display_plan = {**plan, "candidates": [model, comparison or attention]}
    paired = paired_summary(names, score, display_plan)
    for comparator in (whole, attention) if comparison is not None else (whole,):
        paired.extend(
            row
            for row in paired_summary(names, score, {**display_plan, "diagnostic_control": comparator})
            if row["reference"] == comparator
        )
    write_table(REPORTS / (stem + "_paired.csv"), paired)
    write_table(REPORTS / (stem + "_ifeval_per_item.csv"), items)
    coding = item_report(donor_names, OLD_ROOT) + item_report(graft_names, workspace)
    write_table(REPORTS / (stem + "_coding_per_item.csv"), coding)
    decode, math_pairs = summarize_decode(display_plan, coding)
    if_decode, if_pairs = summarize_instruction(display_plan, items)
    write_table(REPORTS / (stem + "_decode.csv"), decode)
    write_table(REPORTS / (stem + "_gsm_decode_pairs.csv"), math_pairs)
    write_table(REPORTS / (stem + "_ifeval_decode.csv"), if_decode)
    write_table(REPORTS / (stem + "_ifeval_decode_pairs.csv"), if_pairs)
    write_table(
        REPORTS / (stem + "_transfer_bounds.csv"), transfer_bounds(plan, names, score["ifeval_direct"])
    )
    floors, considered, selected = decision(names, score, paired, plan)
    outcome = {
        "calibration_input_tokens": tokens,
        "weight_energy_sha256": sha(energy_path),
        "diagnostic_paired_sha256": sha(REPORTS / (stem + "_paired.csv")),
        "minimum_correct_by_task": floors,
        "diagnostic_counts": {
            name: {task: int(matrix[i].sum()) for task, matrix in score.items()}
            for i, name in enumerate(names)
        },
        "evaluated_candidates": considered,
        "selected_for_holdout": selected,
    }
    if decision_path.exists() and read_json(decision_path) != outcome:
        raise ValueError("the sealed intermediate selection would change")
    write_json(decision_path, outcome)
    print(outcome, flush=True)


def main():
    settings = read_json(PLAN)
    plan = verify_lock(settings)
    report(
        plan,
        settings["candidate"],
        settings["attention_reference"],
        (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
    )


if __name__ == "__main__":
    main()
