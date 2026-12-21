"""Paired release-checkpoint evidence for an equal-size successor to Code 3.1."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from drydistill.generation_report import bootstrap
from scripts.ifeval_run import REPORTS, sha, verify, write_json


REPORT = REPORTS / "olmo_code_revision_complementarity"
LATEST = Path("results/ifeval_fusion/math_delta_path/code31_transfer/results/generation")
LAYERED = Path("results/ifeval_fusion/layer_rope512/results/generation")
IF_LEGACY = REPORTS / "ifeval_holdout_per_item.csv"
FORMAL = Path("data/diagnostics")
MODELS = {"code31": "olmo-code31", "code": "olmo-code", "base": "olmo-base", "if": "olmo-if", "math31": "olmo-math31"}
CAP = {"gsm8k": 512, "humaneval": 384}
METRICS = {"gsm8k_raw": "gsm8k", "gsm8k_completed": "gsm8k", "humaneval": "humaneval"}
REPS, SEED = 10_000, 20261219


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def archived():
    subjects = {task: [x["id"] for x in rows(FORMAL / f"{task}.jsonl")] for task in CAP}
    expected = {(task, key) for task, ids in subjects.items() for key in ids}
    if {k: len(v) for k, v in subjects.items()} != {"gsm8k": 1319, "humaneval": 164}:
        raise ValueError("Formal ID universe has changed")
    directories = {k: (LATEST if k in ("code31", "math31") else LAYERED) / model for k, model in MODELS.items()}
    directories["historical_code_if_midpoint"] = LAYERED / "code-if-mean"
    common = None
    arm, source = {}, {}
    for role, path in directories.items():
        config_path = path / "formal.config.json"
        settings = read_json(config_path)
        compare = {k: v for k, v in settings.items() if k not in ("name", "model_hash")}
        if common is None:
            common = compare
        if (compare != common or compare["config"]["math"]["max_new"] != CAP["gsm8k"] or
                compare["config"]["human"]["max_new"] != CAP["humaneval"]):
            raise ValueError("The formal prompts, decoding protocol or scorer differ")
        manifest = (Path("data/models") / MODELS[role] / "source.json") if role in MODELS else Path("artifacts/f/code-if-mean/fusion.json")
        if not manifest.exists() and role == "historical_code_if_midpoint":
            model_hash = read_json(REPORTS / "ifeval_layer_rope_lock.json")["model_sources"]["code-if-mean"]["manifest"]
            if model_hash != settings["model_hash"]:
                raise ValueError("The archived midpoint checkpoint identity does not agree with its original lock")
        else:
            verify(manifest, settings["model_hash"])
        done_path = path / "formal.done.json"
        done = read_json(done_path)
        output = path / "formal.jsonl"
        verify(output, done["sha256"])
        if done["count"] != len(expected) or done["parameters"] != 7_298_011_136 or not all(done["verification"]["top1"]):
            raise ValueError(f"Incomplete native archive at {path}")
        output_rows = rows(output)
        arm[role] = {(x["task"], x["id"]): x for x in output_rows}
        if len(output_rows) != len(expected) or set(arm[role]) != expected:
            raise ValueError(f"Unpaired IDs at {path}")
        source[role] = {"formal_output": str(output), "sha256": done["sha256"], "configuration_sha256": sha(config_path),
                        "receipt_sha256": sha(done_path), "model_hash": settings["model_hash"]}
    return subjects, arm, source


def success(prompt, metric):
    return bool(prompt["correct"] and (metric != "gsm8k_completed" or prompt["finish"] != "length"))


def paired_auxiliary(subjects, arm, donor):
    result, arrays, routing = {}, {}, {}
    for metric, task in METRICS.items():
        rows_ = [(arm["code31"][task, key], arm[donor][task, key]) for key in subjects[task]]
        a = np.asarray([success(c, metric) for c, _ in rows_])
        b = np.asarray([success(d, metric) for _, d in rows_])
        fallback = np.asarray([c["finish"] == "length" and d["finish"] != "length" for c, d in rows_])
        choice = np.where(fallback, b, a)
        arrays[metric] = np.asarray([a, b, a | b, choice], dtype=np.float64)
        status = Counter((c["finish"], d["finish"]) for (c, d), include in zip(rows_, b & ~a, strict=True) if include)
        result[metric] = {"anchor": int(a.sum()), "donor": int(b.sum()), "both": int((a & b).sum()),
            "anchor_only": int((a & ~b).sum()), "donor_only": int((~a & b).sum()), "neither": int((~a & ~b).sum()),
            "oracle": int((a | b).sum()), "donor_only_finish_status": {"/".join(k): v for k, v in status.items()}}
        need_second = np.asarray([c["finish"] == "length" for c, _ in rows_])
        routing[metric] = {"calls": int(need_second.sum()), "accepted_donor": int(fallback.sum()),
            "correct": int(choice.sum()), "gains": int((choice & ~a).sum()), "losses": int((~choice & a).sum()),
            "emitted_token_ratio": (sum(c["tokens"] for c, _ in rows_) + sum(d["tokens"] for (_, d), use in
                zip(rows_, need_second, strict=True) if use)) / sum(c["tokens"] for c, _ in rows_)}
    for label, math in (("raw_macro", "gsm8k_raw"), ("completed_macro", "gsm8k_completed")):
        point, draws = bootstrap({math: arrays[math], "humaneval": arrays["humaneval"]}, REPS, SEED)
        v, s = point["specialty"], draws["specialty"]
        result[label] = {"anchor_percent": v[0], "donor_percent": v[1], "oracle_percent": v[2],
                         "oracle_gain_pp": v[2] - v[:2].max(),
                         "oracle_gain_95_pp": np.quantile(s[2] - s[:2].max(0), [.025, .975]).tolist()}
        routing[label] = {"composite_percent": v[3], "vs_anchor_pp": v[3] - v[0],
                          "vs_anchor_95_pp": np.quantile(s[3] - s[0], [.025, .975]).tolist()}
    return result | {"posthoc_length_cascade": routing}


def legacy_instruction_comparator():
    grid = {}
    with IF_LEGACY.open() as data:
        for x in csv.DictReader(data):
            grid.setdefault(x["model"], {})[x["key"]] = x["strict"] == "True"
    keys = grid["olmo-if"].keys()
    if len(keys) != 413 or any(keys != values.keys() for values in grid.values()):
        raise ValueError("Historical instruction split mismatch")
    left, right = ({i for i, v in grid[k].items() if v} for k in ("olmo-code", "olmo-if"))
    return {"archived_only_older_code": True, "sha256": sha(IF_LEGACY), "code": len(left), "if": len(right),
            "both": len(left & right), "code_only": len(left - right), "if_only": len(right - left),
            "oracle": len(left | right), "mean": sum(grid["code-if-mean"].values()), "n": len(keys)}


def main():
    subjects, arm, source = archived()
    result = {"archives": source, "teacher_cap": CAP, "comparisons": {k: paired_auxiliary(subjects, arm, k) for k in arm if k != "code31"},
              "ifeval_legacy_diagnostic": legacy_instruction_comparator(),
              "cascade_rule": "Call donor when new Code reaches the limit, accept its answer if donor does not reach the limit. Offline diagnostic on already-evaluated test items.",
              "oracle_rule": "Question-wise union with gold.", "bootstrap_reps": REPS, "bootstrap_seed": SEED}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "paired_evidence.json", result)
    for role, data in result["comparisons"].items():
        print(role, data["raw_macro"], data["completed_macro"], data["posthoc_length_cascade"]["raw_macro"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
