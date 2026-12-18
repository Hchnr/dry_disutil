"""Report after all comparison rules have been frozen.

Only complete, paired checkpoints are used. Metric deltas are in percentage
points, except for the multiplicative WikiText PPL ratio.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .eval_data import COMMON, read_jsonl, sha256


def interval(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def lower_is_bad(ci, minimum):
    if ci[0] >= minimum:
        return "pass"
    return "fail" if ci[1] < minimum else "inconclusive"


def high_is_bad(ci, maximum):
    return lower_is_bad([-ci[1], -ci[0]], -maximum)


def combine(checks):
    if "fail" in checks:
        return "fail"
    if "inconclusive" in checks:
        return "inconclusive"
    return "pass"


def paired_accuracy(current, reference, reps, rng):
    # A resampled paired difference has only three possible values. A
    # multinomial over their observed frequencies is the exact empirical
    # bootstrap and avoids a reps x questions integer index array.
    delta = np.asarray(current, dtype=np.int8) - np.asarray(reference, dtype=np.int8)
    freq = np.bincount(delta + 1, minlength=3) / len(delta)
    counts = rng.multinomial(len(delta), freq, size=reps)
    return (counts[:, 2] - counts[:, 0]) * (100.0 / len(delta))


def paired_ppl(current, reference, reps, rng):
    if not all(a["tokens"] == b["tokens"] for a, b in zip(current, reference, strict=True)):
        raise ValueError("different token counts in paired articles")
    tokens = np.array([v["tokens"] for v in current], dtype=np.float64)
    delta = np.array([a["nll"] - b["nll"] for a, b in zip(current, reference)])
    draws = rng.integers(len(current), size=(reps, len(current)))
    return np.exp(delta[draws].sum(1) / tokens[draws].sum(1))


def read_run(directory):
    meta = json.loads((directory / "collected.json").read_text())
    if meta["limit"] is not None:
        raise ValueError("smoke test scores are not valid evaluation runs")
    records = {}
    for task, record in meta["tasks"].items():
        file = directory / f"{task}.jsonl"
        if sha256(file) != record["sha256"]:
            raise ValueError(f"modified run {file}")
        rows = list(read_jsonl(file))
        ids = [row["id"] for row in rows]
        if sorted(set(ids)) != ids or len(rows) != meta["data"][task]["items"]:
            raise ValueError(f"incomplete run {file}")
        records[task] = rows
    return meta, records


def metrics(run, baseline):
    meta, tasks = run
    base_meta, reference = baseline
    for key in ("family", "protocol", "tokenizer_sha256", "data", "nll_backend", "scorer_hashes"):
        if meta[key] != base_meta[key]:
            raise ValueError(f"protocol mismatch on {key}")
    for task in reference:
        if [r["id"] for r in tasks[task]] != [r["id"] for r in reference[task]]:
            raise ValueError("unpaired item IDs")
    cfg = meta["protocol"]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    reps = cfg["bootstrap_reps"]
    result = {"name": meta["alias"], "base": base_meta["alias"],
              "num_parameters": meta["num_parameters"], "weight_bytes": meta["weight_bytes"],
              "checkpoint_bytes": meta["checkpoint_bytes"],
              **{k: meta["speed"][k] for k in ("ttft_ms", "tokens_per_second", "peak_allocated_bytes")},
              "test_seconds": sum(v["seconds"] for v in meta["tasks"].values())}
    bootstrap_delta = []
    checks = []
    for task in COMMON:
        a = np.array([v["correct"] for v in tasks[task]], dtype=np.int8)
        b = np.array([v["correct"] for v in reference[task]], dtype=np.int8)
        draws = paired_accuracy(a, b, reps, rng)
        bootstrap_delta.append(draws)
        result[task] = 100 * a.mean()
        result[task + "_raw"] = 100 * np.mean([v["raw_correct"] for v in tasks[task]])
        result[task + "_pp"] = 100 * (a - b).mean()
        ci = interval(draws)
        result[task + "_pp_low"], result[task + "_pp_high"] = ci
        checks.append(lower_is_bad(ci, -3.0))
    result["macro"] = np.mean([result[task] for task in COMMON])
    result["macro_raw"] = np.mean([result[task + "_raw"] for task in COMMON])
    result["macro_pp"] = np.mean([result[task + "_pp"] for task in COMMON])
    ci = interval(np.mean(bootstrap_delta, axis=0))
    result["macro_pp_low"], result["macro_pp_high"] = ci
    result["general_guard"] = lower_is_bad(ci, -1.0)
    checks.append(result["general_guard"])

    wiki, ref = tasks["wiki_test"], reference["wiki_test"]
    nll = sum(r["nll"] for r in wiki)
    tokens = sum(r["tokens"] for r in wiki)
    result["ppl"] = math.exp(nll / tokens)
    result["ppl_ratio"] = math.exp((nll - sum(r["nll"] for r in ref)) / tokens)
    ci = interval(paired_ppl(wiki, ref, reps, rng))
    result["ppl_ratio_low"], result["ppl_ratio_high"] = ci
    checks.append(high_is_bad(ci, 1.05))
    if meta["family"] == "s":
        result["reduction_percent"] = 100 * (1 - meta["num_parameters"] / base_meta["num_parameters"])
        if meta["num_parameters"] >= base_meta["num_parameters"]:
            checks.append("fail")
        result["s_joint"] = combine(checks) if meta["alias"] != base_meta["alias"] else "reference"
    return result


def report(root, family, baseline_name):
    base = read_run(root / family / baseline_name)
    rows = [metrics(read_run(p.parent), base)
            for p in sorted((root / family).glob("*/collected.json"))]
    stem = root / f"{family}_vs_{baseline_name}"
    stem.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2,
                                                  allow_nan=False) + "\n")
    with stem.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/eval"))
    parser.add_argument("--family", choices=("s", "f"), required=True)
    parser.add_argument("--baseline")
    args = parser.parse_args()
    ref = args.baseline or ("qwen" if args.family == "s" else "olmo-base")
    rows = report(args.root, args.family, ref)
    print(f"{len(rows)} comparisons written to {args.root}/{args.family}_vs_{ref}.csv")


if __name__ == "__main__":
    main()
