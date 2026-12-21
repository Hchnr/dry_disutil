"""Run the fixed dose control under the identical 1,483-item protocol."""

import argparse
from pathlib import Path

import numpy as np

from drydistill.generation import load_rows
from drydistill.generation_report import bootstrap
from scripts import eval_olmo_code_revision_branch_preference as experiment
from scripts import olmo_code_revision_branch_preference as branch
from scripts import report_math_code_channel_formal as scoring
from scripts.ifeval_run import sha, verify, write_json


ORIGINAL_LOCK = experiment.LOCK
ORIGINAL_OUTPUT = experiment.OUTPUT
ORIGINAL_SCORE = experiment.SCORES
CONTROL = "control"
FOLLOWUP = branch.REPORT / "formal_control_registration.json"
COMPARISON = branch.REPORT / "formal_control_comparison.json"


def bind():
    experiment.CANDIDATE = CONTROL
    experiment.MODEL = branch.CACHE / CONTROL
    experiment.MANIFEST = experiment.MODEL / "fusion.json"
    experiment.ROOT = branch.WORK / "formal_control"
    experiment.OUTPUT = experiment.ROOT / "results/generation"
    experiment.LOCK = branch.REPORT / "formal_control_protocol.json"
    experiment.SCORES = branch.REPORT / "formal_control_scores.json"


def freeze():
    if not FOLLOWUP.exists() and ORIGINAL_SCORE.exists():
        raise ValueError("The fixed matched-control experiment must start before full results")
    original = branch.read(ORIGINAL_LOCK)
    bind()
    control = experiment.freeze()
    for key in ("expected_parameters", "expected_ids", "common_settings", "prompt_token_sequences_sha256",
                "teacher_outputs", "bootstrap_seed", "bootstrap_reps"):
        if original[key] != control[key]:
            raise ValueError(f"Formal matched comparison differs on {key}")
    receipt = branch.read(experiment.MANIFEST)
    directed_path = branch.CACHE / "repair" / "fusion.json"
    verify(directed_path, original["candidate_manifest_sha256"])
    directed = branch.read(directed_path)
    for key in ("fit_sha256", "plan_sha256", "projections", "total_parameters"):
        if directed[key] != receipt[key]:
            raise ValueError(f"Existing control differs on {key}")
    ratio = receipt["dose_squared"] / directed["dose_squared"]
    if abs(ratio-1) > 1e-3:
        raise ValueError("Actual BF16 Frobenius displacement no longer matches")
    specs = {"scope": "Fixed random coefficient control after independent 64-item screening",
             "directed_protocol_sha256": sha(ORIGINAL_LOCK), "control_protocol_sha256": sha(experiment.LOCK),
             "directed_manifest_sha256": sha(directed_path), "control_manifest_sha256": sha(experiment.MANIFEST),
             "control_over_directed_displacement_squared": ratio, "wrapper_sha256": sha(Path(__file__)),
             "contrast": "Paired directed minus random control across the original GSM8K and executable HumanEval macro"}
    if FOLLOWUP.exists():
        if branch.read(FOLLOWUP) != specs:
            raise ValueError("Formal matched-control registration has changed")
    else:
        write_json(FOLLOWUP, specs)
    return original, control


def compare(original, control):
    labels = {r["id"]: r["answer"] for r in load_rows("gsm8k")}
    task_ids = original["expected_ids"]
    rows, digests = [], {}
    for lock, name, folder in ((original, "repair", ORIGINAL_OUTPUT / "repair"),
                               (control, CONTROL, experiment.OUTPUT / CONTROL)):
        raw, done = experiment.validated(lock, name, folder)
        digests[name] = done["sha256"]
        by_id = {(r["task"], r["id"]): r for r in raw}
        rows.append(scoring.summaries({task: [by_id[task, i] for i in ids] for task, ids in task_ids.items()}, labels))
    metrics = (*experiment.TASKS, "gsm8k_completed_numeric")
    arrays = {metric: np.asarray([r[metric] for r in rows], dtype=float) for metric in metrics}
    args = (original["bootstrap_reps"], original["bootstrap_seed"])
    points, draws = bootstrap({task: arrays[task] for task in experiment.TASKS}, *args)
    completed = metrics[-1]
    p, d = bootstrap({completed: arrays[completed]}, *args)
    points[completed], draws[completed] = p[completed], d[completed]
    result = {"registration_sha256": sha(FOLLOWUP), "formal_rows_sha256": digests,
              "directed_minus_control": {k: scoring.paired(v[0]-v[1], draws[k][0]-draws[k][1])
                                          for k, v in points.items()},
              "directed_wins_and_losses": {k: [int((a[0] > a[1]).sum()), int((a[0] < a[1]).sum())]
                                            for k, a in arrays.items()},
              "counts_directed_control": {k: a.sum(1).astype(int).tolist() for k, a in arrays.items()}}
    write_json(COMPARISON, result)
    print(result, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "report", "compare"))
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    original, control = freeze()
    if args.action == "freeze":
        print(sha(FOLLOWUP), flush=True)
    elif args.action == "run":
        experiment.generate(control, args.device)
    elif args.action == "report":
        experiment.report(control)
    else:
        compare(original, control)


if __name__ == "__main__":
    main()
