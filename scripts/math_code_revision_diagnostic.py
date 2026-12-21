"""Compare intact Math 3.1 and Code teachers on the original frozen 32+32 diagnostics."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from drydistill.generation import load_rows
from drydistill.generation import run as generate
from drydistill.olmo_decode import decoder_layer_rope
from scripts import math_code_revision as pilot
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_code_revision_diagnostic.json")
SCRIPT = Path("scripts/math_code_revision_diagnostic.py")
LOCK = REPORTS / "math_code_revision_diagnostic_lock.json"
SCORES = REPORTS / "math_code_revision_diagnostic_scores.json"
OUT = Path("results/ifeval_fusion/math_code_revision_diagnostic")


def words(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def grams(tokens):
    return {tokens[i : i + 8] for i in range(len(tokens) - 7)}


def overlap_audit(previous, current):
    a, b = ([words(r["question"]) for r in rows] for rows in (previous, current))
    checks = {"pairs": len(a) * len(b), "exact": 0, "whole_prompt_embedding": 0, "shared_8gram": 0}
    for x, y in ((x, y) for x in a for y in b):
        checks["exact"] += x == y
        x_text, y_text = (" " + " ".join(seq) + " " for seq in (x, y))
        checks["whole_prompt_embedding"] += x_text in y_text or y_text in x_text
        checks["shared_8gram"] += bool(grams(x) & grams(y))
    if any(checks[k] for k in ("exact", "whole_prompt_embedding", "shared_8gram")):
        raise ValueError(f"The original diagnostic overlaps the pilot: {checks}")
    return checks


def freeze(cfg):
    from tokenizers import Tokenizer

    from drydistill.generation import prompt

    verify(pilot.SCORES, cfg["revision_scores_sha256"])
    pilot_cfg = read_json(pilot.PLAN)
    _, old = pilot.protocol(pilot_cfg)
    verify(pilot.MODELS / cfg["model"] / "source.json", cfg["model_source_sha256"])
    anchor = REPORTS / "ifeval_anchor_layer_rope_lock.json"
    graft = REPORTS / "ifeval_layer_graft_lock.json"
    verify(anchor, cfg["original_anchor_lock_sha256"])
    verify(graft, cfg["original_graft_lock_sha256"])
    archive = Path(cfg["code_reference"])
    for file, digest in cfg["code_reference_sha256"].items():
        verify(archive / file, digest)
    verify(archive / "diag.jsonl", read_json(graft)["reference_output_sha256"][str(archive / "diag.jsonl")])
    anchor_lock = read_json(anchor)
    rope_lock = REPORTS / "ifeval_layer_rope_lock.json"
    verify(rope_lock, anchor_lock["layer_rope_lock_sha256"])
    for file, digest in read_json(rope_lock)["position_source_sha256"].items():
        verify(file, digest)

    settings = read_json(archive / "diag.config.json")
    generation = read_json(pilot.baseline.GENERATION)
    if settings["config"] != generation or (settings["batch"], settings["mode"], settings["limit"]) != (
        generation["batch_size"],
        "diag",
        None,
    ):
        raise ValueError("The Code archive used different decoding settings")
    data = Path("data/diagnostics")
    verify(data / "manifest.json", settings["input_hash"])
    verify(generation["tokenizer"], settings["tokenizer_hash"])
    verify(pilot.MODELS / cfg["code_alias"] / "source.json", settings["model_hash"])
    for file, digest in settings["scorer_hashes"].items():
        verify(Path("src/drydistill") / file, digest)
    cohort = {}
    tokenizer = Tokenizer.from_file(generation["tokenizer"])
    native = Tokenizer.from_file(str(pilot.MODELS / cfg["model"] / "tokenizer.json"))
    for task, size in cfg["tasks"].items():
        path = data / f"{task}.jsonl"
        verify(path, read_json(data / "manifest.json")[path.name])
        rows = load_rows(task)
        if len(rows) != size or len({r["id"] for r in rows}) != size:
            raise ValueError(f"The input inventory changed for {task}")
        for row in rows:
            text, _ = prompt(row, generation)
            if (
                tokenizer.encode(text, add_special_tokens=False).ids
                != native.encode(text, add_special_tokens=False).ids
            ):
                raise ValueError(f"New tokenizer tokenizes {row['id']} differently")
        cohort[task] = rows
    pilot_rows = old["evaluation_only_samples"]
    for small, large in (("math", "gsm_diag"), ("code", "mbpp_diag")):
        if {int(r["id"].rsplit("-", 1)[1]) for r in pilot_rows[small]} & {
            int(r["id"].rsplit("-", 1)[1]) for r in cohort[large]
        }:
            raise ValueError(f"Raw example identifiers overlap for {small}")
    checks = overlap_audit(pilot_rows["math"] + pilot_rows["code"], [r for rs in cohort.values() for r in rs])
    expected = {
        "plan_sha256": sha(PLAN),
        "script_sha256": sha(SCRIPT),
        "pilot_scores_sha256": sha(pilot.SCORES),
        "layered_rope_lock_sha256": sha(rope_lock),
        "archived_code_settings": settings,
        "model_source_sha256": cfg["model_source_sha256"],
        "pilot_overlap": checks,
        "same_token_ids": {task: len(rows) for task, rows in cohort.items()},
        "diagnostic_ids": {task: [r["id"] for r in rows] for task, rows in cohort.items()},
    }
    if LOCK.exists() and read_json(LOCK) != expected:
        raise ValueError("The original diagnostic comparison changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, expected)
    return expected


def run(cfg, device):
    lock = freeze(cfg)
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / cfg["model"] / "diag.jsonl").exists() and not (OUT / cfg["model"] / "diag.done.json").exists():
        raise ValueError("A partial diagnostic must be preserved in a separate directory before a fresh run")
    source = pilot.MODELS / cfg["model"]
    for name, (size, checksum) in read_json(pilot.PLAN)["model"]["shards"].items():
        if (source / name).stat().st_size != size:
            raise ValueError(f"Shard size mismatch: {name}")
        verify(source / name, checksum)
    with decoder_layer_rope():
        return generate(cfg["model"], "diag", device, lock["archived_code_settings"]["batch"], output=OUT)


def paired(a, b, indexes):
    difference = np.array(a, dtype=np.int8) - np.array(b, dtype=np.int8)
    ci = np.quantile(difference[indexes].mean(axis=1), [0.025, 0.975])
    return {
        "math31": sum(a),
        "code": sum(b),
        "oracle_union": sum(x or y for x, y in zip(a, b, strict=True)),
        "delta_pp": float(100 * difference.mean()),
        "paired_percentile_95_pp": (100 * ci).tolist(),
    }


def report(cfg):
    lock = freeze(cfg)
    a, b = OUT / cfg["model"], Path(cfg["code_reference"])
    sources, files = {}, {}
    expected = {(task, row) for task, ids in lock["diagnostic_ids"].items() for row in ids}
    params = read_json(pilot.LOCK)["parameter_count"]
    for name, folder in ((cfg["model"], a), (cfg["code_alias"], b)):
        settings = read_json(folder / "diag.config.json")
        model_hash = (
            cfg["model_source_sha256"] if folder == a else lock["archived_code_settings"]["model_hash"]
        )
        if settings != dict(lock["archived_code_settings"], name=name, model_hash=model_hash):
            raise ValueError(f"Mismatched protocol for {name}")
        done = read_json(folder / "diag.done.json")
        if (done["resumed"], done["count"], done["parameters"]) != (0, len(expected), params):
            raise ValueError(f"Interrupted, incomplete, or mismatched diagnostic for {name}")
        log = folder / "diag.jsonl"
        verify(log, done["sha256"])
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        if len(rows) != len(expected) or {(r["task"], r["id"]) for r in rows} != expected:
            raise ValueError(f"Unmatched paired tasks for {name}")
        files[name] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in rows}
        sources[name] = {
            file: sha(folder / file) for file in ("diag.config.json", "diag.done.json", "diag.jsonl")
        }
    results = {}
    math31, code = files[cfg["model"]], files[cfg["code_alias"]]
    for task, ids in lock["diagnostic_ids"].items():
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        indexes = rng.integers(0, len(ids), size=(cfg["bootstrap_reps"], len(ids)))
        metrics = {}
        for metric in cfg["math_metrics"] if task == "gsm_diag" else ("executed",):
            x = [pilot.passed(math31[key], metric) for key in ids]
            y = [pilot.passed(code[key], metric) for key in ids]
            metrics[metric] = paired(x, y, indexes) | {
                "math31_only": [key for key, r, s in zip(ids, x, y, strict=True) if r and not s],
                "code_only": [key for key, r, s in zip(ids, x, y, strict=True) if s and not r],
            }
        results[task] = {
            "metrics": metrics,
            "length_limited": {
                name: sum(rs[key]["finish"] == "length" for key in ids) for name, rs in files.items()
            },
            "rows": [{name: rs[key] for name, rs in files.items()} for key in ids],
        }
    write_json(SCORES, {"lock_sha256": sha(LOCK), "output_hashes": sources, "tasks": results})
    print({task: data["metrics"] for task, data in results.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "run":
        run(cfg, args.device)
    elif args.action == "report":
        report(cfg)
    else:
        print(freeze(cfg)["pilot_overlap"], flush=True)


if __name__ == "__main__":
    main()
