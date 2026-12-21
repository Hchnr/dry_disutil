"""Pair the rebalanced student with the original common-base utility outputs."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
from drydistill.eval_report import paired_accuracy
from scripts import report_query_quality_gate as gate
from scripts import score_rebalanced_fusion_utility as utility
from scripts.ifeval_run import sha, write_json


def matching_inputs(path, tokenizers):
    text = []
    for row in read_jsonl(path):
        text.append(row["prompt"])
        text.extend(row["prompt"] + choice for choice in row["choices"])
    for start in range(0, len(text), 256):
        part = text[start:start + 256]
        first, second = [t.encode_batch(part, add_special_tokens=False) for t in tokenizers]
        if any(a.ids != b.ids for a, b in zip(first, second, strict=True)):
            raise ValueError(f"Different public-base prompt encodings: {path}")
    return len(text)


def interval(draws, cutoff, point):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"delta_pp": float(point), "ci95_pp": [float(lo), float(hi)], "gate": bool(lo >= cutoff)}


def run():
    new = utility.freeze()
    original = utility.read_json(utility.REFERENCE)
    cache = Path("results/query_quality_gate")
    roles = ("teacher", "ffn128")
    tokenizer_paths = Path(original["model_paths"]["teacher"]), Path(new["model_paths"]["ffn128"])
    tokenizers = [Tokenizer.from_file(str(p / "tokenizer.json")) for p in tokenizer_paths]
    values = {r: {} for r in roles}
    draws = {r: [] for r in roles}
    rng = {r: np.random.default_rng(new["settings"]["seed"]) for r in roles}
    counts, witness = {}, {}
    for task in new["gate"]["macro_tasks"]:
        counts[task] = matching_inputs(utility.DATA / f"{task}.jsonl", tokenizers)
        base_config, base = gate.checked_runs(original, cache, "teacher", task)
        witness[task] = {"original": sha(cache / task / "teacher" / f"{task}.jsonl")}
        base_accuracy = np.array([r["correct"] for r in base], dtype=np.int32)
        for role in roles:
            configuration, rows = gate.checked_runs(new, utility.RESULTS, role, task)
            if configuration["protocol"] != base_config["protocol"]:
                raise ValueError(f"Different public-base evaluation protocol: {task}")
            if [(r["id"], r["label"]) for r in rows] != [(r["id"], r["label"]) for r in base]:
                raise ValueError(f"Mismatched public-base labels or items: {task}")
            actual = np.array([r["correct"] for r in rows], dtype=np.int32)
            distribution = paired_accuracy(actual, base_accuracy, new["settings"]["paired_bootstrap"], rng[role])
            witness[task][role] = sha(utility.RESULTS / task / role / f"{task}.jsonl")
            draws[role].append(distribution)
            values[role][task] = interval(distribution, new["gate"]["each_core_task_lower_pp"],
                                          100 * (actual - base_accuracy).mean()) | {"count": len(rows)}
    for role in roles:
        values[role]["macro"] = interval(np.stack(draws[role]).mean(0), new["gate"]["macro_accuracy_lower_pp"],
                                        np.mean([r["delta_pp"] for r in values[role].values()]))
    result = {"old_protocol_sha256": sha(utility.REFERENCE), "combined_protocol_sha256": sha(utility.LOCK),
              "script_sha256": sha(Path(__file__)), "prompt_and_choice_encodings_matched": counts,
              "paired_results": values, "raw_sha256": witness}
    write_json(utility.UTILITY / "public_base_scores.json", result)
    print(values, flush=True)


if __name__ == "__main__":
    run()
