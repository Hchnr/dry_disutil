"""Post-diagnostic sensitivity check. The original 512-token gate and scores stay frozen.

The generator reads its config from the current workspace. Build a separate
working directory with shared immutable input and checkpoint paths so that
the exact same scorer runs without editing the primary protocol or results.
"""

import argparse
import json
import subprocess
import sys
import time
from contextlib import chdir
from pathlib import Path

import numpy as np

from drydistill.generation import source_path
from drydistill.generation_report import TEACHERS, compare, read_scores, scorer_hashes, write_csv

CORE = [*TEACHERS, "mean", "allocate", "olmo-base"]
ROOT = Path("results/length2048").resolve()
PROJECT = Path.cwd()


def prepare():
    cfg = json.loads((PROJECT / "configs/generation.json").read_text())
    cfg["math"]["max_new"] = 2048
    cfg["cache_length"] = 2432
    cfg["version"] += "-length2048"
    (ROOT / "configs").mkdir(parents=True, exist_ok=True)
    for key in ("data", "artifacts"):
        link = ROOT / key
        if not link.exists():
            link.symlink_to(PROJECT / key, target_is_directory=True)
        if link.resolve() != (PROJECT / key).resolve():
            raise ValueError(f"Wrong path {link}")
    path = ROOT / "configs/generation.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Existing control has a different protocol")
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def collect(mode, device, names):
    cfg = prepare()
    if mode == "formal" and not (PROJECT / "results/generation/gate.json").is_file():
        raise ValueError("The diagnostic decision must precede formal evaluation")
    for name in names:
        marker = "source.json" if name.startswith("olmo-") else "fusion.json"
        while not (source_path(name) / marker).is_file():
            time.sleep(5)
        if (ROOT / "results/generation" / name / (mode + ".done.json")).is_file():
            continue
        while True:
            free = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    device.split(":")[-1],
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ]
            )
            if int(free.strip()) > 50 * 1024:
                break
            time.sleep(10)
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "drydistill.generation",
                name,
                "--mode",
                mode,
                "--device",
                device,
                "--batch",
                str(cfg["batch_size"]),
            ],
            cwd=ROOT,
            check=True,
        )


def replay_counts(short_path, long_path, math, code):
    """Check actual decoded prefixes. Different cache layouts can change BF16 trajectories."""

    def keyed(path):
        rows = (json.loads(line) for line in path.read_text().splitlines())
        return {(r["task"], r["id"]): r for r in rows}

    short = keyed(short_path)
    long = keyed(long_path)
    if short.keys() != long.keys():
        raise ValueError("Missing or unmatched length-control questions")
    out = {
        "math_prefix_changed": 0,
        "math_score_changed_with_prefix_change": 0,
        "math_gained_same_prefix": 0,
        "math_lost_same_prefix": 0,
        "code_text_changed": 0,
    }
    for key, a in short.items():
        b = long[key]
        if key[0] == code:
            out["code_text_changed"] += a["text"] != b["text"]
        elif key[0] == math:
            if not b["text"].startswith(a["text"]):
                out["math_prefix_changed"] += 1
                out["math_score_changed_with_prefix_change"] += a["correct"] != b["correct"]
            else:
                out["math_gained_same_prefix"] += a["correct"] < b["correct"]
                out["math_lost_same_prefix"] += a["correct"] > b["correct"]
        else:
            raise ValueError(f"Unexpected task {key[0]}")
    return out


def summarize(mode):
    short, control = read_scores(PROJECT / "results/generation", CORE, mode)
    cfg = prepare()
    with chdir(ROOT):
        long, details = read_scores(Path("results/generation"), CORE, mode)
    math, code = list(short)
    # Hold the official code-task results fixed to isolate the math budget.
    paired = {math: long[math], code: short[code]}
    rows = compare(CORE, paired, cfg["bootstrap"], cfg["seed"], ["mean", "olmo-base"])
    rng = np.random.default_rng(cfg["seed"])
    for i, row in enumerate(rows):
        name = row["name"]
        row["math_512"] = 100 * short[math][i].mean()
        row["math_2048"] = 100 * long[math][i].mean()
        delta = long[math][i] - short[math][i]
        bins, counts = np.unique(delta, return_counts=True)
        draws = rng.multinomial(len(delta), counts / len(delta), size=cfg["bootstrap"])
        row["change_low"], row["change_high"] = np.quantile(100 * (draws @ bins) / len(delta), [0.025, 0.975])
        for key, source in [("512", control), ("2048", details)]:
            row[f"cutoff_{key}"] = source[name][math + "_length_limit"]
            row[f"marked_{key}"] = source[name]["marked"]
            row[f"marked_correct_{key}"] = source[name]["marked_correct"]
            row[f"fallback_correct_{key}"] = source[name]["fallback_correct"]
            row[f"cutoff_correct_{key}"] = source[name]["cutoff_correct"]
        row["code_replay_disagreement"] = int(np.sum(short[code][i] != long[code][i]))
        relative = Path("results/generation") / name / (mode + ".jsonl")
        config = relative.with_suffix(".config.json")
        original, extended = (json.loads((directory / config).read_text()) for directory in [PROJECT, ROOT])
        if scorer_hashes(original) != scorer_hashes(extended) or any(
            original[key] != extended[key] for key in ("model_hash", "input_hash", "tokenizer_hash")
        ):
            raise ValueError(f"Length-control input or scorer mismatch for {name}")
        row.update(replay_counts(PROJECT / relative, ROOT / relative, math, code))
        print(name, row["math_512"], row["math_2048"], row["cutoff_512"], row["cutoff_2048"])
    write_csv(PROJECT / "reports" / f"length_{mode}.csv", rows)
    write_csv(
        PROJECT / "reports" / "paired" / f"length_{math}.csv",
        [
            {"index": i, **dict(zip(CORE, map(int, row), strict=True))}
            for i, row in enumerate(long[math].T)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["diag", "formal"])
    p.add_argument("--names", choices=CORE, nargs="+", default=CORE)
    p.add_argument("--device", default="cuda:6")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        summarize(args.mode)
    else:
        collect(args.mode, args.device, args.names)
