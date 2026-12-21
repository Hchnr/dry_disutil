"""Measure completed and numeric answers on a separate fixed GSM-Hard cohort."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation import early_stop, load_rows, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_rollout_transfer as rollout
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_phase_svamp import label, words

CORPUS = Path("data/diagnostics/gsmhardv2.jsonl")
REVISION = "9a51009fc45ab99b35955b49d89ba6091a904036"
DATA_SHA256 = "2032b0188a49ac0ec38cbe1e695e7d62d6dddc44bbb64f920728aca710e9ddef"
LOCK = REPORTS / "math_rollout_gsmhard_lock.json"
RESULT = REPORTS / "math_rollout_gsmhard_scores.json"
WORK = Path("results/ifeval_fusion/math_rollout_gsmhard")
CONTROLS = ("olmo-code", "math31-the-let-phase-on-code")
ALIASES = (rollout.NAME, *CONTROLS)
METRICS = ("completed_numeric", "numeric_fallback", "completion_rate")


def grams(text):
    normalized = tuple(re.sub(r"\d+", "number", token) for token in words(text))
    return {normalized[i:i + 8] for i in range(len(normalized) - 7)}


def model_path(alias):
    if alias == rollout.NAME:
        return rollout.ARTIFACT
    if alias == "olmo-code":
        return rollout.phase.pilot.MODELS / alias
    return Path("/tmp/dry_disutil_20261218/math_phase_the_let") / alias


def receipt(alias):
    return model_path(alias) / ("source.json" if alias == "olmo-code" else "fusion.json")


def freeze():
    verify(CORPUS, DATA_SHA256)
    diagnostic.freeze(read_json(diagnostic.PLAN))
    previous = read_json(rollout.phase.PLAN)
    current = read_json(rollout.PLAN)
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tokenizer = Tokenizer.from_file(settings["tokenizer"])
    prior = [r["question"] for task in ("gsm_diag", "mbpp_diag") for r in load_rows(task)]
    prior += [r["Body"] + " " + r["Question"] for r in read_json(Path("data/diagnostics/svamp.json"))]
    prior += [item[0] for item in current["stories"]]
    prior += [f"{story} {q} {body}" for split in ("construction", "independent")
              for story, a, b, body in previous[split] for q in (a, b)]
    blocked = set().union(*(grams(text) for text in prior))
    candidates = []
    for index, line in enumerate(CORPUS.read_text().splitlines()):
        entry = json.loads(line)
        if not blocked & grams(entry["input"]):
            candidates.append({"id": f"gsmhard-{index:04d}", "task": "gsm_diag",
                               "question": entry["input"], "answer": str(entry["target"])})
    candidates.sort(key=lambda r: hashlib.sha256(f"drydistill/gsmhard/rollout/v1/{r['id']}".encode()).digest())
    chosen, seen = [], set()
    for row in candidates:
        fragments = grams(row["question"])
        if not fragments or seen & fragments:
            continue
        seen.update(fragments)
        text, limit = prompt(row, settings)
        chosen.append({"row": row, "input_ids": rollout.phase.ids(tokenizer, text), "limit": limit})
        if len(chosen) == 96:
            break
    if len(chosen) != 96:
        raise ValueError(f"Too few disjoint inputs: {len(chosen)}")
    result = {"source_revision": REVISION, "source_sha256": DATA_SHA256, "script_sha256": sha(__file__),
              "rollout_config_sha256": sha(rollout.PLAN), "diagnostic_lock_sha256": sha(diagnostic.LOCK),
              "settings": settings, "cohort": chosen, "eligible": len(candidates),
              "calibration_tokens": 0, "formal_gate": False, "primary_metric": METRICS[0]}
    if LOCK.exists() and read_json(LOCK) != result:
        raise ValueError("The independent GSM-Hard diagnostic changed")
    if not LOCK.exists():
        write_json(LOCK, result)
    return result


@torch.inference_mode()
def run(alias, device):
    locked = freeze()
    settings = locked["settings"]
    folder = model_path(alias)
    source = receipt(alias)
    manifest = read_json(source)
    if alias == "olmo-code":
        shards = {r["path"]: r["lfs"]["oid"] for r in manifest["entries"] if r["path"].endswith(".safetensors")}
    else:
        shards = manifest["shards"]
        own_lock = rollout.LOCK if alias == rollout.NAME else REPORTS / "math_phase_the_let_lock.json"
        verify(own_lock, manifest["lock_sha256"])
    for name, digest in shards.items():
        verify(folder / name, digest)
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"{alias}.json"
    if path.exists():
        raise FileExistsError(path)
    torch.cuda.set_device(device)
    tok = Tokenizer.from_file(settings["tokenizer"])
    model = load_model(folder, device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("The evaluation model has a different parameter budget")
    items = sorted(((r["row"], r["input_ids"], r["limit"]) for r in locked["cohort"]), key=lambda r: len(r[1]))
    rows = []
    with decoder_layer_rope():
        dec = Decoder(model, batch=settings["batch_size"], context=settings["cache_length"])
        verification = dec.verify(items[0][1][:40])
        print(alias, "GSM-Hard ready", verification, flush=True)
        for row, text, count, reason in dec.generate(items, settings["stops"], tok, early_stop):
            rows.append({"id": row["id"], "text": text, "tokens": count, "finish": reason} | score(row, text))
            if len(rows) % 24 == 0:
                print(alias, "completed", len(rows), flush=True)
    if len(rows) != len(items):
        raise ValueError("Independent evaluation did not finish")
    write_json(path, {"lock_sha256": sha(LOCK), "receipt_sha256": sha(source), "verification": verification, "rows": rows})


def report():
    locked = freeze()
    ids = [item["row"]["id"] for item in locked["cohort"]]
    models, checksums = {}, {}
    for alias in ALIASES:
        path = WORK / f"{alias}.json"
        result = read_json(path)
        verify(LOCK, result["lock_sha256"])
        verify(receipt(alias), result["receipt_sha256"])
        models[alias] = {row["id"]: row for row in result["rows"]}
        if len(result["rows"]) != len(ids) or set(models[alias]) != set(ids):
            raise ValueError("The original paired input IDs changed")
        checksums[alias] = {"output_sha256": sha(path), "verification": result["verification"],
                            "receipt_sha256": result["receipt_sha256"]}
    indexes = np.random.default_rng(20261219).integers(0, len(ids), size=(10_000, len(ids)))
    values = {}
    for metric in METRICS:
        counts = {alias: [label(rows[i], metric) for i in ids] for alias, rows in models.items()}
        values[metric] = {
            "correct": {alias: sum(items) for alias, items in counts.items()},
            "vs_controls": {alias: diagnostic.paired(counts[rollout.NAME], counts[alias], indexes) for alias in CONTROLS},
        }
    write_json(RESULT, {"lock_sha256": sha(LOCK), "models": checksums, "n": len(ids), "metrics": values,
                        "rows": {n: {i: {k: v for k, v in row.items() if k != "text"} for i, row in data.items()}
                                 for n, data in models.items()}})
    print(values, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("alias", nargs="?", choices=ALIASES)
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "report":
        report()
    elif args.alias is not None:
        run(args.alias, args.device)
    else:
        parser.error("run requires a model alias")
