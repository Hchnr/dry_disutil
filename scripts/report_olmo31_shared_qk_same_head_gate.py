"""Pair the full utility target panel against the dense same-head Math reference."""

from pathlib import Path

import numpy as np

from scripts import score_olmo31_shared_qk_utility as study
from scripts.ifeval_run import sha


def report():
    plan = study.freeze()
    rng = np.random.default_rng(plan["settings"]["seed"])
    archives, comparisons, samples = {}, {}, []
    for task in study.TASKS:
        for role in (study.LOCAL, study.DENSE):
            path = study.WORK / task / role
            for p in (path / "collected.json", path / f"{task}.jsonl"):
                archives[str(p)] = sha(p)
        inputs = [study.gate.checked_runs(plan, study.WORK, role, task) for role in (study.LOCAL, study.DENSE)]
        comparison, draws = study.contrast(plan, *inputs, task, rng)
        comparisons[task] = comparison
        if task != "wiki_test":
            samples.append(draws)
    comparisons["macro"] = {
        "delta_pp": float(np.mean([comparisons[t]["delta_pp"] for t in study.TASKS[1:]])),
        "ci95_pp": np.quantile(np.stack(samples).mean(0), [.025, .975]).tolist(),
    }
    policy = plan["gate"]
    flags = {
        "ppl": comparisons["wiki_test"]["ci95_pct"][1] <= policy["wiki_test_ppl_upper_relative_percent"],
        "macro": comparisons["macro"]["ci95_pp"][0] >= policy["macro_accuracy_lower_pp"],
        "each": all(comparisons[t]["ci95_pp"][0] >= policy["each_core_task_lower_pp"] for t in study.TASKS[1:]),
    }
    out = {
        "protocol_sha256": sha(study.LOCK), "comparison_script_sha256": sha(Path(__file__)),
        "scope": "Use the same original public utility thresholds on the dense same-output-head Math "
                 "reference. This secondary paired comparison applies the exact full original panel.",
        "comparisons": comparisons, "paired_archives": archives, "passed_each": flags,
        "passed_all": all(flags.values()),
    }
    study.WRITE(study.REPORT / "same_head_dense.json", out)
    print(comparisons, flags, flush=True)


if __name__ == "__main__":
    report()
