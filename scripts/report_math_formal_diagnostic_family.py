"""Apply the original paired bootstrap and a two-candidate correction."""

import json
from pathlib import Path

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import eval_math_delta_formal as directional
from scripts import eval_math_dpo_formal as dpo
from scripts import math_code_channel_formal as formal
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json


def read_run(folder, alias, model_sha, settings, expected):
    if read_json(folder / "formal.config.json") != dict(settings, name=alias, model_hash=model_sha):
        raise ValueError(f"Formal generation settings differ for {alias}")
    receipt = read_json(folder / "formal.done.json")
    if (receipt["count"], receipt["resumed"], receipt["parameters"]) != (len(expected), 0, 7_298_011_136):
        raise ValueError(f"Incomplete formal receipt for {alias}")
    path = folder / "formal.jsonl"
    verify(path, receipt["sha256"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    records = {(r["task"], r["id"]): r["correct"] for r in rows}
    if len(rows) != len(expected) or set(records) != expected:
        raise ValueError(f"Missing or duplicate formal cases for {alias}")
    return records


def main():
    cfg = read_json(formal.PLAN)
    original = formal.freeze(cfg)
    locks = {"dpo": read_json(dpo.LOCK), "directional": read_json(directional.LOCK)}
    verify(dpo.LOCK, locks["directional"]["sibling_dpo_registration_sha256"])
    scores = {"dpo": dpo.SCORES, "directional": directional.SCORES}
    utility = {"dpo": dpo.UTILITY, "directional": directional.UTILITY}
    inputs = {
        "code": (Path(cfg["code_layered_formal_cache"]), "olmo-code", sha(formal.model_paths(cfg, "olmo-code")[1])),
        "math31": (formal.OUTPUTS / "olmo-math31", "olmo-math31", sha(formal.model_paths(cfg, "olmo-math31")[1])),
    }
    for arm, root, protocol in (("dpo", dpo.ROOT, dpo.LOCK), ("directional", directional.ROOT, directional.LOCK)):
        lock = locks[arm]
        verify(protocol, read_json(scores[arm])["formal_lock_sha256"])
        fields = "common_settings", "expected_ids", "bootstrap_seed", "bootstrap_reps"
        if any(lock[k] != original[k] for k in fields):
            raise ValueError(f"Noncanonical formal protocol for {arm}")
        alias = lock["candidate"]
        inputs[arm] = (root / "results/generation" / alias, alias, lock["candidate_manifest_sha256"])
    names = tuple(inputs)
    by_task = original["expected_ids"]
    expected = {(task, idx) for task, ids in by_task.items() for idx in ids}
    collected = {name: read_run(*args, original["common_settings"], expected) for name, args in inputs.items()}
    correct = {task: np.asarray([[collected[n][task, i] for i in ids] for n in names], dtype=float)
               for task, ids in by_task.items()}
    point, draws = bootstrap(correct, original["bootstrap_reps"], original["bootstrap_seed"])
    macro, paired = point["specialty"], draws["specialty"]
    table = {}
    for i, name in enumerate(names[2:], start=2):
        delta = paired[i] - paired[:2].max(axis=0)
        gate, = read_json(utility[name] / "quality_gate_decisions.json").values()
        verify(utility[name] / "protocol.json", gate["protocol_sha256"])
        corrected = np.quantile(delta, [.0125, .9875]).tolist()
        table[name] = {"gain_pp": float(macro[i] - max(macro[:2])), "original_95_pp": np.quantile(delta, [.025, .975]).tolist(),
                       "bonferroni_97_5_pp": corrected, "utility": gate["qualification"],
                       "joint_adjusted_gate_pass": corrected[0] > 0 and gate["qualification"] == "pass",
                       "formal_sha256": sha(scores[name]), "utility_csv_sha256": sha(utility[name] / "quality_gate.csv")}
    result = {"macro_accuracy_percent": dict(zip(names, macro.tolist(), strict=True)),
              "raw_task_counts": {k: dict(zip(names, a.sum(1).tolist(), strict=True)) for k, a in correct.items()},
              "candidates": table}
    write_json(REPORTS / "math_formal_diagnostic_family.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
