"""Use equally many verified teacher trajectories for both frozen format families."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.ifeval_swiglu_depth import solve_depth_adaptive

STEM = "ifeval_swiglu_balance"
PLAN = Path(f"configs/{STEM}.json")
RUNNER = Path(f"scripts/{STEM}.py")
SHARED = Path("scripts/ifeval_swiglu_format.py")
SOLVER = Path("scripts/ifeval_swiglu_depth.py")
ROOT = Path("results/ifeval_fusion/swiglu_balance")
COVERAGE = REPORTS / f"{STEM}_coverage.json"
KINDS = ("square", "angle")


def measure_training_coverage(samples, responses, required):
    fit = {"square": [], "angle": []}
    available = {"square": 0, "angle": 0}
    for sample in samples:
        if sample["group"] != "if_fit":
            continue
        kind = sample["kind"]
        answer = responses[sample["id"]]
        available[kind] += 1
        if answer["score"]["exact_format"] and answer["score"]["eos"]:
            fit[kind].append({"id": sample["id"], "decision_positions": len(answer["tokens"])})
    return {
        "registered_fit_counts": available,
        "exact_fit_counts": {kind: len(rows) for kind, rows in fit.items()},
        "positions_by_format": {
            kind: sum(row["decision_positions"] for row in rows) for kind, rows in fit.items()
        },
        "accepted_teacher_trajectories": fit,
        "balanced_fit_ready": all(available[kind] == len(fit[kind]) == required for kind in KINDS),
    }


def main():
    cfg = read_json(PLAN)
    verify(SHARED, cfg["shared_swiglu_runner_sha256"])
    verify(SOLVER, cfg["margin_solver_source_sha256"])
    spec = spec_from_file_location("swiglu_balanced_runner", SHARED)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.STEM = STEM
    runner.PLAN = PLAN
    runner.RUNNER = RUNNER
    runner.LOCK = REPORTS / f"{STEM}_lock.json"
    runner.RECEIPT = REPORTS / f"{STEM}_capture.json"
    runner.ENERGY = REPORTS / f"{STEM}_feasibility.json"
    runner.PROBE = REPORTS / f"{STEM}_natural_probe.json"
    runner.DECISION = REPORTS / f"{STEM}_decision.json"
    runner.ROOT = ROOT
    runner.ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_swiglu_balance")
    runner.CAPTURE = ROOT / "captured_natural_and_forced.pt"
    runner.solve_output = solve_depth_adaptive
    shared_export = runner.fit_and_export

    def balanced_export(settings, device):
        runner.verify_lock(settings)
        receipt = read_json(runner.RECEIPT)
        verify(runner.LOCK, receipt["lock_sha256"])
        result = measure_training_coverage(
            settings["samples"], receipt["teacher"], settings["exact_fit_answers_per_format"]
        )
        result["lock_sha256"] = sha(runner.LOCK)
        result["capture_receipt_sha256"] = sha(runner.RECEIPT)
        result["input_tokens_before_candidate"] = sum(receipt["input_tokens"].values())
        if COVERAGE.exists() and read_json(COVERAGE) != result:
            raise ValueError("the frozen exact-format training coverage changed")
        write_json(COVERAGE, result)
        print("verified independent training-format counts", result["exact_fit_counts"], flush=True)
        if result["balanced_fit_ready"]:
            shared_export(settings, device)

    runner.fit_and_export = balanced_export
    runner.main()


if __name__ == "__main__":
    main()
