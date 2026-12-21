"""Compare fixed-scalar and whole-model baselines on exact formal pairs."""

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_fixed_late_merge as fixed
from scripts import eval_olmo31_standard_merges as standard
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired


def report():
    left, right = [fixed.prior.read(p) for p in (fixed.FORMAL, standard.FORMAL)]
    for key in ("settings", "expected_ids", "prompt_sha256", "parameters", "bootstrap", "archive"):
        if left[key] != right[key]:
            raise ValueError(f"Physical candidate comparison has differing scope: {key}")
    names = fixed.ROLES + standard.ROLES
    indexed, pins = {}, {}
    expected = {(task, item) for task, ids in left["expected_ids"].items() for item in ids}
    for run in (fixed, standard):
        summary = run.REPORT / "scores.json"
        proof = fixed.prior.read(summary)
        verify(run.FORMAL, proof["protocol_sha256"])
        pins[str(summary)] = sha(summary)
        for role in run.ROLES:
            source = run.RAW / f"{role}.json"
            verify(source, proof["raw_sha256"][role])
            pins[str(source)] = proof["raw_sha256"][role]
            payload = fixed.prior.read(source)
            verify(run.FORMAL, payload["protocol_sha256"])
            verify(run.REPORT / f"{role}.json", payload["checkpoint_sha256"])
            data = {(r["task"], r["id"]): r for r in payload["rows"]}
            if set(data) != expected or len(payload["rows"]) != len(expected):
                raise ValueError(f"Missing records for {role}")
            indexed[role] = data
    results = {}
    for mode in ("raw", "true_eos"):
        scores = {task: np.asarray([[bool(indexed[n][task, i]["correct"]) and (
            mode == "raw" or task != "gsm8k" or indexed[n][task, i]["finish"] == "eos")
            for i in ids] for n in names], dtype=float) for task, ids in left["expected_ids"].items()}
        points, draws = bootstrap(scores, *left["bootstrap"])
        point, samples = points["specialty"], draws["specialty"]
        baseline = [names.index(role) for role in standard.ROLES]
        comparisons = {}
        for role in fixed.ROLES:
            i = names.index(role)
            comparisons[role] = {key: paired(point[i] - point[j], samples[i] - samples[j])
                                 for key, j in zip(standard.ROLES, baseline, strict=True)}
            comparisons[role]["max_standard"] = paired(point[i] - point[baseline].max(),
                                                       samples[i] - samples[baseline].max(axis=0))
        results[mode] = {"specialty": dict(zip(names, map(float, point), strict=True)), "fixed_vs_standard": comparisons}
    write_json(standard.REPORT / "fixed_vs_standard.json", {"pins": pins, "results": results})
    print(results, flush=True)


if __name__ == "__main__":
    report()
