"""Apply the predeclared M3 gate and report paired math/code comparisons."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .eval_report import combine, interval
from .generation import DIAG, FORMAL, load_rows, source_path

TEACHERS = ("olmo-math", "olmo-code")
ROOT = Path("results/generation")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approved_decoders():
    """Identify runs differing only in the preflight, including controls run from a subdirectory."""
    audit = Path(__file__).resolve().parents[2] / "configs" / "decode_audit.json"
    return json.loads(audit.read_text()) if audit.is_file() else {}


def scorer_hashes(meta):
    # The two audited preflights have the same AST outside Decoder.verify.
    # Keep the actual source hashes in the original per-run records.
    hashes = dict(meta["scorer_hashes"])
    original = hashes["olmo_decode.py"]
    hashes["olmo_decode.py"] = approved_decoders().get(original, original)
    return hashes


def read_scores(root, names, mode):
    """Use original task IDs as the common row order, never completion order."""
    tasks = DIAG if mode == "diag" else FORMAL
    keys = {t: [r["id"] for r in load_rows(t)] for t in tasks}
    output = {t: [] for t in tasks}
    extras = {}
    protocol = None
    cfg = json.loads(Path("configs/generation.json").read_text())
    manifest = Path("data/diagnostics/manifest.json")
    input_hash = sha(manifest)
    tokenizer_hash = sha(Path(cfg["tokenizer"]))
    files = json.loads(manifest.read_text())
    for task in tasks:
        path = manifest.parent / f"{task}.jsonl"
        if files[path.name] != sha(path):
            raise ValueError(f"Modified question file: {path}")
    for name in names:
        folder = root / name
        path = folder / (mode + ".jsonl")
        info = json.loads((folder / (mode + ".done.json")).read_text())
        meta = json.loads((folder / (mode + ".config.json")).read_text())
        if (
            meta["limit"] is not None
            or meta["name"] != name
            or meta["mode"] != mode
            or info["sha256"] != sha(path)
        ):
            raise ValueError(f"Incomplete or changed evaluation: {name}")
        source = source_path(name) / ("source.json" if name.startswith("olmo-") else "fusion.json")
        if sha(source) != meta["model_hash"]:
            raise ValueError(f"Changed checkpoint: {name}")
        common = {k: meta[k] for k in ("config", "input_hash", "tokenizer_hash", "scorer_hashes")}
        common["scorer_hashes"] = scorer_hashes(meta)
        if protocol is None:
            protocol = common
        if protocol != common or (name != "double" and meta["batch"] != meta["config"]["batch_size"]):
            raise ValueError(f"Mismatched protocols: {name}")
        if (
            meta["input_hash"] != input_hash
            or meta["tokenizer_hash"] != tokenizer_hash
            or meta["config"] != cfg
        ):
            raise ValueError("Input, tokenizer or scoring configuration changed")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if info["count"] != len(records) or len(records) != sum(map(len, keys.values())):
            raise ValueError(f"Unexpected row count: {name}")
        extras[name] = {
            "parameters": info["parameters"],
            "seconds": info["wall_seconds"],
            "peak_bytes": info["peak_bytes"],
            "tokens": sum(r["tokens"] for r in records),
        }
        for task in tasks:
            d = {r["id"]: r for r in records if r["task"] == task}
            if d.keys() != set(keys[task]) or any(r["correct"] not in (0, 1) for r in d.values()):
                raise ValueError(f"Missing IDs or invalid scores: {name}/{task}")
            output[task].append([d[k]["correct"] for k in keys[task]])
            extras[name][task + "_length_limit"] = sum(r["finish"] == "length" for r in d.values())
            if task in ("gsm_diag", "gsm8k"):
                extras[name]["marked"] = sum(r["has_marker"] for r in d.values())
                extras[name]["marked_correct"] = sum(r["correct"] for r in d.values() if r["has_marker"])
                extras[name]["fallback_correct"] = sum(
                    r["correct"] for r in d.values() if not r["has_marker"]
                )
                extras[name]["cutoff_correct"] = sum(
                    r["correct"] for r in d.values() if r["finish"] == "length"
                )
                extras[name]["no_number"] = sum(r["answer"] is None for r in d.values())
            else:
                for verdict in ("pass", "syntax", "wrong", "exception", "timeout", "terminated"):
                    extras[name]["code_" + verdict] = sum(r["verdict"] == verdict for r in d.values())
    return {task: np.array(rows, dtype=np.float64) for task, rows in output.items()}, extras


def decide(positive, scores):
    if set(positive) != set(TEACHERS) or any(v not in range(4) for v in positive.values()):
        raise ValueError("Need all three layers for each teacher")
    beats_weaker = {task: scores["allocate"][task] > min(scores[t][task] for t in TEACHERS) for task in DIAG}
    return {
        "positive_layers": positive,
        "diagnostic_counts": scores,
        "beats_weaker": beats_weaker,
        "start_m3": min(positive.values()) >= 2 and all(beats_weaker.values()),
    }


def gate():
    names = [*TEACHERS, "allocate"]
    raw, _ = read_scores(ROOT, names, "diag")
    if any(x.shape != (3, 32) for x in raw.values()):
        raise ValueError("Diagnostics require 32 questions per task")
    counts = {name: {t: int(v[i].sum()) for t, v in raw.items()} for i, name in enumerate(names)}
    positive = {}
    for teacher in TEACHERS:
        path = Path("results/s") / teacher / "m1.json"
        stats = json.loads(path.read_text())
        if stats["model"] != teacher or set(stats["layers"]) != {"1", "16", "32"}:
            raise ValueError(f"Incomplete local probe: {teacher}")
        positive[teacher] = stats["weight_positive_layers"]
    outcome = decide(positive, counts)
    target = ROOT / "gate.json"
    if target.exists() and json.loads(target.read_text()) != outcome:
        raise ValueError("The M3 decision has changed")
    target.write_text(json.dumps(outcome, indent=2) + "\n")
    print(target.read_text())


def bootstrap(raw, reps, seed):
    """Resample each task separately, keeping questions paired across methods."""
    rng = np.random.default_rng(seed)
    means, draws = {}, {}
    for key, x in raw.items():
        n = x.shape[1]
        means[key] = 100 * x.mean(1)
        # Draw question IDs, independent of how many other models are in
        # the comparison. Batching limits memory even with 10,000 draws.
        draws[key] = np.empty((len(x), reps), dtype=np.float64)
        for start in range(0, reps, 256):
            size = min(256, reps - start)
            ids = rng.integers(n, size=(size, n))
            ids += n * np.arange(size)[:, None]
            counts = np.bincount(ids.ravel(), minlength=size * n).reshape(size, n)
            draws[key][:, start : start + size] = (100 / n) * (x @ counts.T)
    means["specialty"] = np.mean(list(means.values()), axis=0)
    draws["specialty"] = np.mean(list(draws.values()), axis=0)
    return means, draws


def compare(names, raw, reps, seed, baselines=()):
    values, samples = bootstrap(raw, reps, seed)
    teachers = [names.index(t) for t in TEACHERS]
    rows = []
    for i, name in enumerate(names):
        row = {"name": name}
        for task, point in values.items():
            # The best teacher can switch in every resample. For the macro
            # reference take the max of the two means, not the mean of maxima.
            row[task] = point[i]
            row[task + "_vs_best"] = point[i] - point[teachers].max()
            boot = samples[task]
            delta = boot[i] - boot[teachers].max(0)
            row[task + "_low"], row[task + "_high"] = interval(delta)
        for ref in baselines:
            idx = names.index(ref)
            row["vs_" + ref] = values["specialty"][i] - values["specialty"][idx]
            lo, hi = interval(samples["specialty"][i] - samples["specialty"][idx])
            row["vs_" + ref + "_low"] = lo
            row["vs_" + ref + "_high"] = hi
        rows.append(row)
    return rows


def teacher_overlap(names, raw):
    """Partition each task by the two teachers' outcomes before inspecting students."""
    math_idx, code_idx = (names.index(t) for t in TEACHERS)
    rows = []
    for task, values in raw.items():
        groups = 2 * values[math_idx].astype(int) + values[code_idx].astype(int)
        for mask, label in enumerate(("neither", "code_only", "math_only", "both")):
            selected = groups == mask
            correct = values[:, selected].sum(axis=1)
            rows.append(
                {
                    "benchmark": task,
                    "group": label,
                    "items": int(selected.sum()),
                    **{name: int(count) for name, count in zip(names, correct, strict=True)},
                }
            )
    return rows


def write_csv(file, rows):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report(mode):
    cfg = json.loads(Path("configs/fusion.json").read_text())
    protocol = json.loads(Path("configs/generation.json").read_text())
    names = ["olmo-base", *TEACHERS, *cfg["m1"], *cfg["m2"]]
    if mode == "formal":
        names.remove("double")
        if json.loads((ROOT / "gate.json").read_text())["start_m3"]:
            names.extend(cfg["m3"])
        general = {
            row["name"]: row for row in json.loads(Path("results/eval/f_vs_olmo-base.json").read_text())
        }
    raw, extra = read_scores(ROOT, names, mode)
    if mode == "formal" and [len(raw[t][0]) for t in FORMAL] != [1319, 164]:
        raise ValueError("Formal evaluation requires complete GSM8K and HumanEval")
    refs = ["mean", "pair", "random", "task", "ties", "tsv", "actmat", "olmo-base"]
    if "small_joint" in names:
        refs.extend(["small_after", "small_math", "small_code"])
    rows = compare(names, raw, protocol["bootstrap"], protocol["seed"], refs)
    for row in rows:
        name = row["name"]
        row.update(extra[name])
        if mode == "formal":
            g = general[name]
            meta = json.loads((ROOT / name / "formal.config.json").read_text())
            general_meta = json.loads((Path("results/eval/f") / name / "collected.json").read_text())
            marker = "source.json" if name.startswith("olmo-") else "fusion.json"
            if (
                general_meta["source_hashes"][marker] != meta["model_hash"]
                or general_meta["tokenizer_sha256"] != meta["tokenizer_hash"]
            ):
                raise ValueError(f"General and specialty evaluations used different inputs: {name}")
            if row["parameters"] != g["num_parameters"]:
                raise ValueError(f"Checkpoint parameter mismatch: {name}")
            for key in ("macro", "macro_pp", "macro_pp_low", "macro_pp_high", "general_guard"):
                row[key] = g[key]
            row["enhancement"] = (
                "pass"
                if row["specialty_low"] > 0
                else "fail"
                if row["specialty_high"] <= 0
                else "inconclusive"
            )
            row["equal_size"] = row["parameters"] == extra[TEACHERS[0]]["parameters"]
            row["f_joint"] = (
                "reference"
                if name in ("olmo-base", *TEACHERS)
                else "different_size"
                if not row["equal_size"]
                else combine([row["general_guard"], row["enhancement"]])
            )
        print(
            name,
            *(round(row[t], 3) for t in [*raw, "specialty", "specialty_vs_best"]),
            row.get("f_joint", "diagnostic"),
        )
    write_csv(Path("reports") / f"f_{mode}.csv", rows)
    write_csv(Path("reports/f") / f"overlap_{mode}.csv", teacher_overlap(names, raw))
    for task, values in raw.items():
        records = [
            {"index": i, **dict(zip(names, map(int, row), strict=True))} for i, row in enumerate(values.T)
        ]
        write_csv(Path("reports/paired") / f"f_{task}.csv", records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["gate", "diag", "formal"])
    args = p.parse_args()
    if args.mode == "gate":
        gate()
    else:
        report(args.mode)


if __name__ == "__main__":
    main()
