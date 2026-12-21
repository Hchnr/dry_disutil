"""Reproduce the formal physical DPO contrast and add a two-diagnostic interval."""

from pathlib import Path

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import eval_math_dpo_formal as run
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

OUT = REPORTS / "math_full_sequence_dpo_formal_family_ci.json"


def main():
    locked = run.protocol()
    run.bind_formal(locked)
    original = read_json(run.SCORES)
    verify(run.LOCK, original["formal_lock_sha256"])
    names = ("olmo-code", "olmo-math31", locked["candidate"])
    archived = {}
    for name in names:
        path = run.OUTPUTS / name
        verify(path / "formal.jsonl", original["run_provenance"][name]["formal_output_sha256"])
        rows, _ = run.formal.validate_rows(
            path, locked, name, locked["expected_ids"], locked["common_settings"]
        )
        archived[name] = {(r["task"], r["id"]): int(r["correct"]) for r in rows}
    arr = {
        task: np.asarray(
            [[archived[n][task, i] for i in locked["expected_ids"][task]] for n in names], dtype=np.float64
        )
        for task in ("gsm8k", "humaneval")
    }
    means, draws = bootstrap(arr, locked["bootstrap_reps"], locked["bootstrap_seed"])
    baseline = means["specialty"][:2].max()
    estimate = float(means["specialty"][2] - baseline)
    paired = draws["specialty"][2] - draws["specialty"][:2].max(axis=0)
    ordinary = np.quantile(paired, [0.025, 0.975]).tolist()
    original_ci = original["primary"]["specialty"]["candidate_vs_max_teacher"]
    if not np.allclose(ordinary, original_ci["paired_95_pp"]) or not np.isclose(
        estimate, original_ci["estimate_pp"]
    ):
        raise ValueError("the original single-diagnostic contrast is not reproduced")
    report = {
        "script_sha256": sha(Path(__file__)),
        "frozen_formal_result_sha256": sha(run.SCORES),
        "candidate": names[2],
        "point_estimate_pp": estimate,
        "paired_95_pp": ordinary,
        "family_size": 2,
        "per_diagnostic_coverage": 0.975,
        "bonferroni_family_95_pp": np.quantile(paired, [0.0125, 0.9875]).tolist(),
    }
    write_json(OUT, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
