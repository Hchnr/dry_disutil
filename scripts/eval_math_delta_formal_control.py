"""Run the existing equal-displacement control and compare it with the directed student."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from drydistill.generation import load_rows
from drydistill.generation_report import bootstrap
from scripts import eval_math_delta_formal as directional
from scripts import eval_math_dpo_formal as official
from scripts import math_delta_path_protocol as experiment
from scripts import report_math_code_channel_formal as scoring
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

LOCK = REPORTS / "math_delta_path_formal_control_lock.json"
SCORES = REPORTS / "math_delta_path_formal_control_scores.json"
PAIRED = REPORTS / "math_delta_path_formal_control_comparison.json"
ROOT = experiment.WORK / "formal_control"
OUTPUTS = ROOT / "results/generation"
UTILITY = REPORTS / "math_delta_path_formal_control_general"
CONTROL = "uniform"


def freeze():
    previous = directional.freeze()
    control_path = experiment.receipt(CONTROL)
    control = read_json(control_path)
    verify(control_path, experiment.checked_run("holdout", CONTROL)["checkpoint_sha256"])
    verify(experiment.LOCK, control["lock_sha256"])
    directed = read_json(experiment.receipt(directional.CANDIDATE))
    for field in ("fit_lock_sha256", "fit_sha256", "total_parameters"):
        if control[field] != directed[field]:
            raise ValueError(f"the fixed control differs from the directed checkpoint in {field}")
    energy = [sum(m["actual_squared_displacement"]) for m in (directed, control)]
    if abs(energy[1] / energy[0] - 1) > 1e-5:
        raise ValueError("the already exported weights are not displacement-matched")
    paired_reference = directional.ROOT / "results/generation" / directional.CANDIDATE
    files = {f: sha(paired_reference / f) for f in ("formal.jsonl", "formal.config.json", "formal.done.json")}
    verify(directional.LOCK, read_json(directional.SCORES)["formal_lock_sha256"])
    verify(paired_reference / "formal.jsonl", read_json(paired_reference / "formal.done.json")["sha256"])
    locked = previous | {
        "kind": "Mechanism comparison using the already exported uniform-coordinate control",
        "candidate": CONTROL,
        "candidate_manifest_sha256": sha(control_path),
        "holdout_candidate_output_sha256": sha(experiment.data_path("holdout", CONTROL)),
        "directed_registration_sha256": sha(directional.LOCK),
        "directed_frozen_scores_sha256": sha(directional.SCORES),
        "directed_frozen_run": files,
        "actual_displacement_squared": dict(zip((directional.CANDIDATE, CONTROL), energy, strict=True)),
        "mechanism_primary": "paired directed minus uniform original GSM8K/HumanEval task macro",
        "mechanism_secondary": ["raw GSM8K", "executed HumanEval", "GSM8K completed and correct"],
        "assessment": "The directed result was known before the same-dose formal control was run. "
        "Use item pairing to compare the fixed checkpoints, not the selection procedure across seeds.",
        "multiple_diagnostics": "The control is not an additional candidate in the original acceptance family.",
        "source_sha256": {str(f): sha(f) for f in (Path(__file__), Path(official.__file__), Path(directional.__file__))},
    }
    if LOCK.exists() and read_json(LOCK) != locked:
        raise ValueError("the formal control changed after registration")
    if not LOCK.exists():
        write_json(LOCK, locked)
    return locked


def bind():
    official.LOCK, official.SCORES = LOCK, SCORES
    official.ROOT, official.OUTPUTS = ROOT, OUTPUTS
    official.UTILITY, official.UTILITY_RESULTS = UTILITY, experiment.WORK / "formal_control_general"
    official.experiment = SimpleNamespace(LOCK=experiment.LOCK, ART=experiment.ARTIFACTS)


def general(locked, device):
    from scripts import score_olmo_channel_swap_choices as choice

    choice.MODEL = experiment.receipt(CONTROL).parent
    choice.MANIFEST = locked["candidate_manifest_sha256"]
    choice.ALIAS = "math_delta_path_uniform"
    official.choice_tool = lambda _: choice
    official.general(locked | {"candidate": read_json(experiment.receipt(CONTROL))["method"]}, device)


def comparison(locked):
    verify(LOCK, read_json(SCORES)["formal_lock_sha256"])
    tasks = locked["expected_ids"]
    names = [directional.CANDIDATE, CONTROL]
    indicators = []
    labels = {r["id"]: r["answer"] for r in load_rows("gsm8k")}
    for name, folder in (
        (names[0], directional.ROOT / "results/generation" / names[0]),
        (names[1], OUTPUTS / names[1]),
    ):
        rows, _ = official.formal.validate_rows(folder, locked | {"candidate": name}, name, tasks,
                                                locked["common_settings"])
        lookup = {(r["task"], r["id"]): r for r in rows}
        indicators.append(scoring.summaries({t: [lookup[t, i] for i in ids] for t, ids in tasks.items()}, labels))
    metrics = ("gsm8k", "humaneval", "gsm8k_completed_numeric")
    values = {m: np.asarray([v[m] for v in indicators], dtype=float) for m in metrics}
    point, draws = bootstrap({m: values[m] for m in metrics[:2]}, locked["bootstrap_reps"], locked["bootstrap_seed"])
    completed, completed_draws = bootstrap({metrics[2]: values[metrics[2]]}, locked["bootstrap_reps"],
                                            locked["bootstrap_seed"])
    point[metrics[2]], draws[metrics[2]] = completed[metrics[2]], completed_draws[metrics[2]]
    result = {"registration_sha256": sha(LOCK), "formal_control_scores_sha256": sha(SCORES),
              "counts": {m: dict(zip(names, map(int, a.sum(axis=1)), strict=True)) for m, a in values.items()},
              "directional_minus_uniform": {m: scoring.paired(p[0] - p[1], draws[m][0] - draws[m][1])
                                             for m, p in point.items()}}
    write_json(PAIRED, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report", "general"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    locked = freeze()
    bind()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    elif args.stage == "run":
        official.run_formal(locked, args.device)
    elif args.stage == "report":
        official.report_formal(locked)
        comparison(locked)
    else:
        general(locked, args.device)
