"""Retest the fixed Fisher objective with enough iterations to verify its original residual bound."""

from pathlib import Path

from scripts import eval_pythia_fisher_readout as original
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

BASELINE = original.LOCK
REPORT = original.REPORT / "converged"
LOCK = REPORT / "protocol.json"
FAILURE = original.REPORT / "initial_solver_failure.json"


def freeze():
    if LOCK.exists():
        p = read_json(LOCK)
        for name, fingerprint in p["sources"].items():
            verify(Path(name), fingerprint)
        return p
    p = read_json(BASELINE)
    for name, fingerprint in p["sources"].items():
        verify(Path(name), fingerprint)
    for name in ("construction.json", "per_document.json", "scores.json"):
        if (BASELINE.parent / name).exists():
            raise ValueError("There is an earlier constructed model or held-out result")
    if not FAILURE.exists():
        write_json(FAILURE, {"original_protocol_sha256": sha(BASELINE), "iterations": p["cg_limit"],
                             "relative_residual": 0.037620190531015396, "allowed": p["gradient_residual_limit"],
                             "unscaled_quadratic_kl": 0.05747758969664574,
                             "reason": "Initial solver terminated before any checkpoint export or held-out scoring."})
    sources = p["sources"] | {str(path): sha(path) for path in (Path(__file__), BASELINE, FAILURE)}
    p = p | {"sources": sources, "cg_limit": 128,
             "numerical_recovery": "Increase the iteration allowance only. Keep the same Fisher system, "
                                   "damping, residual tolerance, step constraint, data, and outcome gate."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


if __name__ == "__main__":
    original.freeze = freeze
    original.REPORT, original.LOCK = REPORT, LOCK
    original.WORK = original.WORK / "converged"
    original.run()
