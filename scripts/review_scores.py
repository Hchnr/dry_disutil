"""Recompute paired quality estimates and decisions from published scores, with NumPy only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from drydistill.eval_data import COMMON
from drydistill.eval_report import combine, high_is_bad, interval, lower_is_bad, paired_accuracy, paired_ppl
from drydistill.generation_report import compare, teacher_overlap

ROOT = Path("reports")
SIZES = {
    "piqa": 1838,
    "arc_easy": 2376,
    "hellaswag": 10042,
    "wiki_test": 60,
    "gsm_diag": 32,
    "mbpp_diag": 32,
    "gsm8k": 1319,
    "humaneval": 164,
}


def rows(path):
    with (ROOT / path).open() as stream:
        return list(csv.DictReader(stream))


def read_table(family, task, names):
    data = rows(f"paired/{family}_{task}.csv")
    if [int(r["index"]) for r in data] != list(range(SIZES[task])):
        raise ValueError(f"Missing or disordered data for {family}/{task}")
    if task == "wiki_test":
        return {n: [{"tokens": int(r["tokens"]), "nll": float(r[n])} for r in data] for n in names}
    values = np.array([[float(r[n]) for r in data] for n in names])
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"Non-binary answers for {family}/{task}")
    return values


def check(row, **expected):
    for key, value in expected.items():
        observed = row[key]
        valid = (
            observed == value
            if isinstance(value, str)
            else np.isclose(float(observed), value, rtol=1e-10, atol=1e-9)
        )
        if not valid:
            raise ValueError(f"{row['name']}/{key}: {observed} vs {value}")


def verify_general(family):
    config = json.loads(Path("configs/eval.json").read_text())
    reference = "qwen" if family == "s" else "olmo-base"
    data = rows(f"{family}_vs_{reference}.csv")
    names = [r["name"] for r in data]
    idx = names.index(reference)
    tasks = {t: read_table(family, t, names) for t in COMMON}
    wiki = read_table(family, "wiki_test", names)

    def ppl(docs):
        return np.exp(sum(r["nll"] for r in docs) / sum(r["tokens"] for r in docs))

    for i, row in enumerate(data):
        rng = np.random.default_rng(config["bootstrap_seed"])
        reps = config["bootstrap_reps"]
        name = row["name"]
        draws, checks = [], []
        for task, x in tasks.items():
            samples = paired_accuracy(x[i], x[idx], reps, rng)
            draws.append(samples)
            lo, hi = interval(samples)
            check(
                row,
                **{
                    task: 100 * x[i].mean(),
                    task + "_pp": 100 * (x[i] - x[idx]).mean(),
                    task + "_pp_low": lo,
                    task + "_pp_high": hi,
                },
            )
            checks.append(lower_is_bad([lo, hi], -3))
        lo, hi = interval(np.mean(draws, axis=0))
        guard = lower_is_bad([lo, hi], -1)
        check(
            row,
            macro=100 * np.mean([x[i].mean() for x in tasks.values()]),
            macro_pp=100 * np.mean([(x[i] - x[idx]).mean() for x in tasks.values()]),
            macro_pp_low=lo,
            macro_pp_high=hi,
            general_guard=guard,
        )
        lo, hi = interval(paired_ppl(wiki[name], wiki[reference], reps, rng))
        check(
            row,
            ppl=ppl(wiki[name]),
            ppl_ratio=ppl(wiki[name]) / ppl(wiki[reference]),
            ppl_ratio_low=lo,
            ppl_ratio_high=hi,
        )
        if family == "s" and name != reference:
            smaller = int(row["num_parameters"]) < int(data[idx]["num_parameters"])
            check(
                row,
                s_joint=combine([*checks, guard, high_is_bad([lo, hi], 1.05), "pass" if smaller else "fail"]),
            )
    print(f"{family}: verified {len(data)} general evaluations")
    return {r["name"]: r for r in data}


def verify_specialty(mode, general, length=False):
    config = json.loads(Path("configs/generation.json").read_text())
    prefix = "length" if length else "f"
    data = rows(f"{prefix}_{mode}.csv")
    names = [r["name"] for r in data]
    math, code = ("gsm_diag", "mbpp_diag") if mode == "diag" else ("gsm8k", "humaneval")
    raw = {math: read_table(prefix, math, names), code: read_table("f", code, names)}
    baselines = [n for n in names if "vs_" + n in data[0]]
    computed = compare(names, raw, config["bootstrap"], config["seed"], baselines)
    for row, scored in zip(data, computed, strict=True):
        check(row, **scored)
        name = row["name"]
        if mode == "formal" and not length:
            g = general[name]
            check(
                row,
                general_guard=g["general_guard"],
                macro=float(g["macro"]),
                parameters=int(g["num_parameters"]),
            )
            enhanced = (
                "pass"
                if scored["specialty_low"] > 0
                else "fail"
                if scored["specialty_high"] <= 0
                else "inconclusive"
            )
            status = (
                "reference"
                if name.startswith("olmo-")
                else "different_size"
                if row["parameters"] != general["olmo-math"]["num_parameters"]
                else combine([enhanced, g["general_guard"]])
            )
            check(row, f_joint=status)
    if not length:
        overlap = [{key: str(v) for key, v in r.items()} for r in teacher_overlap(names, raw)]
        if overlap != rows(f"f/overlap_{mode}.csv"):
            raise ValueError("Incorrect teacher overlap counts")
    print(f"{prefix}/{mode}: verified {len(data)} paired math and code comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", choices=["s", "f", "length"], nargs="+", default=["s", "f", "length"])
    args = parser.parse_args()
    if "s" in args.groups:
        verify_general("s")
    if "f" in args.groups:
        general = verify_general("f")
        for mode in ("diag", "formal"):
            verify_specialty(mode, general)
    if "length" in args.groups:
        for mode in ("diag", "formal"):
            verify_specialty(mode, None, length=True)
