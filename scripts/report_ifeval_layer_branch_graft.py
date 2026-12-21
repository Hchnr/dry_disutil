"""Compare equally sized BF16 branch grafts, including their completion behavior."""

from collections import defaultdict

import numpy as np

from scripts.ifeval_anchor_layer_rope import LOCK as OLD_LOCK
from scripts.ifeval_anchor_layer_rope import ROOT as OLD_ROOT
from scripts.ifeval_anchor_layer_rope import aliases
from scripts.ifeval_fusion_scores import item_report
from scripts.ifeval_layer_branch_graft import (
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
from scripts.report_ifeval_layer_graft import summarize_decode
from scripts.report_ifeval_output_layer_rope import coding_scores, instruction_scores
from scripts.report_ifeval_upstream_format import transfer_bounds

STEM = "ifeval_layer_branch_graft"


def summarize_instruction(plan, rows):
    archive = defaultdict(dict)
    for row in rows:
        archive[row["model"]][row["key"]] = row
    summary = []
    for name, cases in archive.items():
        summary.append(
            {
                "model": name,
                "strict_correct": sum(row["strict"] for row in cases.values()),
                "loose_correct": sum(row["loose"] for row in cases.values()),
                "generated_token_median": float(
                    np.median([row["generated_tokens"] for row in cases.values()])
                ),
                "length_limit": sum(row["finish"] == "length" for row in cases.values()),
            }
        )
    contrasts = []
    for candidate in plan["candidates"]:
        refs = [plan["anchor"], plan["whole_layer_reference"]]
        if len(plan["candidates"]) > 1 and candidate == plan["candidates"][0]:
            refs.append(plan["candidates"][1])
        for ref in refs:
            matched = {key: (previous, archive[candidate][key]) for key, previous in archive[ref].items()}
            groups = defaultdict(list)
            for previous, modified in matched.values():
                groups[previous["finish"], modified["finish"]].append((previous, modified))
            for (finish_ref, finish_candidate), condition in groups.items():
                contrasts.append(
                    {
                        "reference": ref,
                        "candidate": candidate,
                        "reference_finish": finish_ref,
                        "candidate_finish": finish_candidate,
                        "items": len(condition),
                        "reference_strict_correct": sum(previous["strict"] for previous, _ in condition),
                        "candidate_strict_correct": sum(modified["strict"] for _, modified in condition),
                    }
                )
    return summary, contrasts


def main():
    plan = read_json(PLAN)
    verify_lock(plan)
    energy = read_json(ENERGY)
    verify(LOCK, energy["lock_sha256"])
    for name in plan["candidates"]:
        manifest = read_json(ARTIFACTS / name / "fusion.json")
        verify(ENERGY, manifest["branch_energy_sha256"])
        if manifest["total_parameters"] != 7_298_011_136:
            raise ValueError(f"graft changed parameter count: {name}")
    refs = aliases(plan)
    whole = plan["whole_layer_reference"]
    evaluation = {**plan, "candidates": [whole, *plan["candidates"]]}
    new_names = evaluation["candidates"]
    old = coding_scores(evaluation, True, workspace=ROOT)
    new = coding_scores(evaluation, False, workspace=ROOT)
    names = [*refs, *new_names]
    score = {task: np.concatenate([old[task], new[task]], axis=0) for task in old}
    score["ifeval_direct"], items = instruction_scores(
        evaluation, names, read_json(OLD_LOCK), workspace=ROOT, artifacts=ARTIFACTS
    )
    if {task: matrix.shape for task, matrix in score.items()} != {
        task: (len(names), count) for task, count in plan["diagnostics"].items()
    }:
        raise ValueError("branch graft diagnostics differ from the frozen splits")
    paired = paired_summary(names, score, plan)
    paired.extend(
        row
        for row in paired_summary(names, score, {**plan, "diagnostic_control": whole})
        if row["reference"] == whole
    )
    write_table(REPORTS / (STEM + "_paired.csv"), paired)
    write_table(REPORTS / (STEM + "_ifeval_per_item.csv"), items)
    coding = item_report(refs, OLD_ROOT) + item_report(new_names, ROOT)
    write_table(REPORTS / (STEM + "_coding_per_item.csv"), coding)
    decode, math_pairs = summarize_decode(plan, coding)
    instruction_decode, instruction_pairs = summarize_instruction(plan, items)
    write_table(REPORTS / (STEM + "_decode.csv"), decode)
    write_table(REPORTS / (STEM + "_gsm_decode_pairs.csv"), math_pairs)
    write_table(REPORTS / (STEM + "_ifeval_decode.csv"), instruction_decode)
    write_table(REPORTS / (STEM + "_ifeval_decode_pairs.csv"), instruction_pairs)
    write_table(
        REPORTS / (STEM + "_transfer_bounds.csv"), transfer_bounds(plan, names, score["ifeval_direct"])
    )
    floors, considered, selected = decision(names, score, paired, plan)
    outcome = {
        "calibration_input_tokens": 0,
        "weight_energy_sha256": sha(ENERGY),
        "diagnostic_paired_sha256": sha(REPORTS / (STEM + "_paired.csv")),
        "minimum_correct_by_task": floors,
        "diagnostic_counts": {
            name: {task: int(matrix[i].sum()) for task, matrix in score.items()}
            for i, name in enumerate(names)
        },
        "evaluated_candidates": considered,
        "selected_for_holdout": selected,
    }
    if DECISION.exists() and read_json(DECISION) != outcome:
        raise ValueError("the sealed branch graft decision would change")
    write_json(DECISION, outcome)
    print(outcome, flush=True)


if __name__ == "__main__":
    main()
