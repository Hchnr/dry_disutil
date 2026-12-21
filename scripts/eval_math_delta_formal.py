"""Run the fixed source-direction student under the original full protocols."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from scripts import eval_math_dpo_formal as official
from scripts import math_delta_path_protocol as experiment
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

LOCK = REPORTS / "math_delta_path_formal_lock.json"
SCORES = REPORTS / "math_delta_path_formal_scores.json"
ROOT = experiment.WORK / "formal_diagnostic"
UTILITY = REPORTS / "math_delta_path_formal_general"
CANDIDATE = "directional"


def freeze():
    older = official.protocol()
    receipt = experiment.receipt(CANDIDATE)
    manifest = read_json(receipt)
    verify(experiment.LOCK, manifest["lock_sha256"])
    fit = REPORTS / "math_delta_path_fit_lock.json"
    verify(fit, manifest["fit_lock_sha256"])
    verify(receipt, experiment.checked_run("holdout", CANDIDATE)["checkpoint_sha256"])
    inherited = ("teacher_manifests_sha256", "expected_parameters", "expected_tasks", "expected_ids",
                 "common_settings", "bootstrap_seed", "bootstrap_reps", "prompt_token_sequences_sha256",
                 "primary", "supplemental", "code_layered_formal_cache", "math_layered_formal_cache",
                 "original_full_generation_lock_sha256", "original_teacher_outputs")
    lock = {k: older[k] for k in inherited}
    lock |= {"kind": "Second frozen formal diagnostic, of the source-direction BF16 student",
             "candidate": CANDIDATE, "candidate_manifest_sha256": sha(receipt), "candidate_fit_lock_sha256": sha(fit),
             "development_scores_sha256": sha(REPORTS / "math_delta_path_develop_scores.json"),
             "holdout_candidate_output_sha256": sha(experiment.data_path("holdout", CANDIDATE)),
             "preregistered_development_failed": not read_json(REPORTS / "math_delta_path_develop_scores.json")["qualifies"],
             "sibling_dpo_registration_sha256": sha(official.LOCK),
             "multiple_diagnostics": "Keep the original 95% intervals and separately report Bonferroni 97.5% intervals.",
             "source_sha256": {str(f): sha(f) for f in (Path(__file__), Path(official.__file__))}}
    if LOCK.exists() and read_json(LOCK) != lock:
        raise ValueError("Formal directional diagnostic changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, lock)
    return lock


def bind():
    official.LOCK, official.SCORES = LOCK, SCORES
    official.ROOT, official.OUTPUTS = ROOT, ROOT / "results/generation"
    official.UTILITY, official.UTILITY_RESULTS = UTILITY, experiment.WORK / "formal_general"
    official.experiment = SimpleNamespace(LOCK=experiment.LOCK, ART=experiment.ARTIFACTS)


def general(locked, device):
    from scripts import score_olmo_channel_swap_choices as choice

    choice.MODEL = experiment.receipt(CANDIDATE).parent
    choice.MANIFEST = locked["candidate_manifest_sha256"]
    choice.ALIAS = "math_delta_path_directional"
    official.choice_tool = lambda _: choice
    actual = read_json(experiment.receipt(CANDIDATE))["method"]
    official.general(locked | {"candidate": actual}, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report", "general"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    frozen = freeze()
    bind()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    elif args.stage == "run":
        official.run_formal(frozen, args.device)
    elif args.stage == "report":
        official.report_formal(frozen)
    else:
        general(frozen, args.device)
