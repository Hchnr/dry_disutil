"""Paired planned comparisons and a 2×2 analysis of calibration.

The paired bootstrap is stratified by task. For each document, subtract total
log losses before resampling, retain the document's token count and exponentiate
the resulting weighted mean. The estimand is a PPL ratio, not a mean of ratios.
"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .eval_data import COMMON
from .eval_report import interval, read_run


def paired_means(delta, reps, rng):
    scores, counts = np.unique(delta, return_counts=True)
    freq = counts / counts.sum()
    samples = rng.multinomial(len(delta), freq, size=reps)
    return (samples @ scores) / len(delta)


def contrast(record_sets, coefficients, rng, reps):
    """Give one coefficient per checkpoint. Coefficients sum to zero."""
    coeff = np.asarray(coefficients, dtype=np.float64)
    if not np.isclose(coeff.sum(), 0) or len(coeff) != len(record_sets):
        raise ValueError("contrasts need one weight per run and a zero sum")
    out, boot = {}, []
    for task in (*COMMON, "wiki_test"):
        arrays = [d[task] for d in record_sets]
        keys = ("id", "tokens") if task == "wiki_test" else ("id", "label")
        expected = [[r[k] for k in keys] for r in arrays[0]]
        if any([[r[k] for k in keys] for r in a] != expected for a in arrays[1:]):
            raise ValueError(f"{task} rows do not align")
        if task == "wiki_test":
            tokens = np.asarray([r["tokens"] for r in arrays[0]])
            nll_diff = coeff @ np.asarray([[r["nll"] for r in a] for a in arrays])
            draws = rng.integers(len(tokens), size=(reps, len(tokens)))
            log_ratios = nll_diff[draws].sum(1) / tokens[draws].sum(1)
            out["ppl_ratio"] = float(np.exp(nll_diff.sum() / tokens.sum()))
            out["ppl_ratio_low"], out["ppl_ratio_high"] = interval(np.exp(log_ratios))
        else:
            diff = coeff @ np.asarray([[r["correct"] for r in a] for a in arrays])
            draws = 100 * paired_means(diff, reps, rng)
            out[task + "_pp"] = float(100 * diff.mean())
            out[task + "_pp_low"], out[task + "_pp_high"] = interval(draws)
            boot.append(draws)
    out["macro_pp"] = float(np.mean([out[task + "_pp"] for task in COMMON]))
    out["macro_pp_low"], out["macro_pp_high"] = interval(np.mean(boot, axis=0))
    return out


def single_comparisons():
    for width in (4480, 4096, 3328):
        ww = f"{width}_weight_weight"
        yield f"{width}_pure_minus_norm", {ww: 1, f"{width}_norm": -1}
        yield f"{width}_cal32_minus_pure", {f"{width}_cal_cal32": 1, ww: -1}
    ww = "4096_weight_weight"
    for other in ("random", "lila", "weight_delete", "fold"):
        yield f"4096_pure_minus_{other}", {ww: 1, f"4096_{other}": -1}
    for other in ("random", "fold"):
        yield f"4096_cal32_minus_{other}", {"4096_cal_cal32": 1, f"4096_{other}": -1}
    for n in (4, 32):
        cw = f"4096_cal_weight{n}"
        wc = f"4096_weight_cal{n}"
        cc = f"4096_cal_cal{n}"
        for label, a, b in [
            ("selection_keep_weight_c", cw, ww), ("selection_keep_cal_c", cc, wc),
            ("coefficient_keep_weight_pairs", wc, ww), ("coefficient_keep_cal_pairs", cc, cw),
            ("cal_both_minus_pure", cc, ww), ("ridge_minus_pure", f"4096_weight_ridge{n}", ww),
            ("ridge_minus_pair_cal", f"4096_weight_ridge{n}", wc),
            ("norm_ridge_minus_norm", f"4096_norm_ridge{n}", "4096_norm"),
            ("weight_ridge_minus_norm_ridge", f"4096_weight_ridge{n}", f"4096_norm_ridge{n}"),
        ]:
            yield f"4096_{label}_{n}", {a: 1, b: -1}
        yield f"4096_selection_{n}", {cw: .5, ww: -.5, cc: .5, wc: -.5}
        yield f"4096_coefficient_{n}", {wc: .5, ww: -.5, cc: .5, cw: -.5}
        yield f"4096_interaction_{n}", {cc: 1, cw: -1, wc: -1, ww: 1}
    yield "4096_cal32_minus_cal4", {"4096_cal_cal32": 1, "4096_cal_cal4": -1}


def fusion_comparisons():
    for other in ("mean", "task", "ties", "tsv", "actmat", "pair", "random",
                  "olmo-math", "olmo-code", "math_ffn", "code_ffn"):
        yield f"allocate_minus_{other}", {"allocate": 1, other: -1}
    for other in ("small_after", "small_math", "small_code", "allocate"):
        yield f"small_joint_minus_{other}", {"small_joint": 1, other: -1}


def summarize(root, family):
    @lru_cache(maxsize=None)
    def loaded(name):
        return read_run(root / family / name)
    results = []
    definitions = single_comparisons() if family == "s" else fusion_comparisons()
    for name, terms in definitions:
        if not all((root / family / key / "collected.json").exists() for key in terms):
            continue
        runs = [loaded(key) for key in terms]
        common = ("protocol", "tokenizer_sha256", "data", "nll_backend", "scorer_hashes")
        if any(meta[key] != runs[0][0][key] for meta, _ in runs for key in common):
            raise ValueError(f"incompatible runs for {name}")
        cfg = runs[0][0]["protocol"]
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        stats = contrast([data for _, data in runs], list(terms.values()), rng, cfg["bootstrap_reps"])
        results.append({"name": name, "terms": json.dumps(terms), **stats})
    if not results:
        raise RuntimeError("no complete pairs")
    path = root / f"{family}_contrasts"
    path.with_suffix(".json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    with path.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=("s", "f"))
    parser.add_argument("--root", type=Path, default=Path("results/eval"))
    args = parser.parse_args()
    print(f"{len(summarize(args.root, args.family))} paired contrasts")
