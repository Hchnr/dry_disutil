"""Independently execute the channel student's programs on original MBPP test IDs."""

import argparse
import hashlib
import json
from concurrent import futures
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.generation import early_stop, load_rows, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import math_code_channel_swap as channel
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_phase_svamp import grams, words

CORPUS = Path("data/diagnostics/mbpp_author_full.jsonl")
REVISION = "f82046ba5aabbbb427dbfd38a254d26bff08b533"
DATA_SHA256 = "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"
LOCK = REPORTS / "math_code_channel_mbpp_lock.json"
SCORES = REPORTS / "math_code_channel_mbpp_scores.json"
WORK = Path("results/ifeval_fusion/math_code_channel_mbpp")
ALIASES = ("olmo-code", "math31-the-let-phase-on-code", "math31-code-gated-channels")


def model_path(cfg, name):
    if name == cfg["candidate"]:
        return channel.ARTIFACTS / name
    if name == cfg["anchor"]:
        return channel.anchor_path(cfg)
    return channel.sources.MODELS / name


def receipt(cfg, name):
    return model_path(cfg, name) / ("source.json" if name == "olmo-code" else "fusion.json")


def freeze(cfg):
    verify(CORPUS, DATA_SHA256)
    channel.freeze(cfg)
    verify(receipt(cfg, cfg["candidate"]), read_json(channel.SCORES)["candidate_manifest_sha256"])
    locked = read_json(diagnostic.LOCK)
    settings = locked["archived_code_settings"]["config"]
    expected = {
        "source_revision": REVISION, "source_sha256": DATA_SHA256, "script_sha256": sha(__file__),
        "channel_lock_sha256": sha(channel.LOCK), "diagnostic_sha256": sha(diagnostic.LOCK),
        "checkpoints": {name: sha(receipt(cfg, name)) for name in ALIASES},
        "settings": settings, "calibration_tokens": 0, "formal_gate": False,
    }
    if LOCK.exists():
        result = read_json(LOCK)
        if any(result[k] != value for k, value in expected.items()):
            raise ValueError("The independent MBPP protocol changed")
        return result
    previous = [r["question"] for task in ("mbpp_diag", "humaneval") for r in load_rows(task)]
    previous += [row["question"] for group in ("fit_code", "held_code") for row in cfg[group]]
    protected = read_json(Path("configs/math_phase_transfer.json"))
    previous += protected["protect_code"] + protected["independent_code"]
    forbidden = set().union(*(grams(words(q)) for q in previous))
    exact = {words(q) for q in previous}
    raw = [json.loads(line) for line in CORPUS.read_text().splitlines()]
    raw = [r for r in raw if 11 <= r["task_id"] <= 510]
    if len(raw) != 500 or len({r["task_id"] for r in raw}) != 500:
        raise ValueError("Unexpected MBPP test inventory")
    raw.sort(key=lambda r: hashlib.sha256(f"drydistill/mbpp/channel/v1/{r['task_id']}".encode()).digest())
    tok = Tokenizer.from_file(settings["tokenizer"])
    rejected, cohort = [], []
    for item in raw:
        key, text = item["task_id"], item["text"].strip()
        if item["test_setup_code"].strip() or len(item["test_list"]) < 2:
            rejected.append([key, "test setup or insufficient assertions"])
            continue
        if words(text) in exact or grams(words(text)) & forbidden:
            rejected.append([key, "same text or shared 8gram"])
            continue
        referee = check(item["code"], item["test_list"])
        if referee != "pass":
            rejected.append([key, f"author reference verdict: {referee}"])
            continue
        row = {"id": f"mbpp-test-{key}", "task": "mbpp_diag", "question": text, "tests": item["test_list"]}
        text, budget = prompt(row, settings)
        cohort.append({"row": row, "input": tok.encode(text, add_special_tokens=False).ids, "limit": budget})
        exact.add(words(row["question"]))
        forbidden.update(grams(words(row["question"])))
        if len(cohort) == 128:
            break
    if len(cohort) != 128:
        raise ValueError("Too few executable, nonoverlapping reference programs")
    result = expected | {"cohort": cohort, "excluded_before_selection": rejected}
    write_json(LOCK, result)
    return result


@torch.inference_mode()
def run(cfg, name, device):
    frozen = freeze(cfg)
    settings = frozen["settings"]
    folder = model_path(cfg, name)
    source = receipt(cfg, name)
    manifest = read_json(source)
    shards = manifest.get("shards")
    if shards is None:
        shards = {e["path"]: e["lfs"]["oid"] for e in manifest["entries"] if e["path"].endswith(".safetensors")}
    for file, digest in shards.items():
        verify(folder / file, digest)
    WORK.mkdir(parents=True, exist_ok=True)
    output = WORK / f"{name}.json"
    if output.exists():
        raise FileExistsError(output)
    torch.cuda.set_device(device)
    tok = Tokenizer.from_file(settings["tokenizer"])
    model = load_model(folder, device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("The code-test model changed parameter budgets")
    inputs = sorted(((r["row"], r["input"], r["limit"]) for r in frozen["cohort"]), key=lambda r: len(r[1]))
    with decoder_layer_rope(), futures.ThreadPoolExecutor(4) as executor:
        decoder = Decoder(model, batch=settings["batch_size"], context=settings["cache_length"])
        validation = decoder.verify(inputs[0][1][:40])
        jobs = []
        for row, text, count, reason in decoder.generate(inputs, settings["stops"], tok, early_stop):
            jobs.append(({"id": row["id"], "text": text, "tokens": count, "finish": reason}, executor.submit(score, row, text)))
            if len(jobs) % 32 == 0:
                print(name, "generated", len(jobs), flush=True)
        responses = [row | scored.result() for row, scored in jobs]
    if len(responses) != len(inputs):
        raise ValueError("Incomplete execution run")
    write_json(output, {"lock_sha256": sha(LOCK), "source_sha256": sha(source),
                        "verification": validation, "rows": responses})


def report(cfg):
    frozen = freeze(cfg)
    ids = [item["row"]["id"] for item in frozen["cohort"]]
    models, sources = {}, {}
    for name in ALIASES:
        path = WORK / f"{name}.json"
        result = read_json(path)
        verify(LOCK, result["lock_sha256"])
        verify(receipt(cfg, name), result["source_sha256"])
        rows = result["rows"]
        if len(rows) != len(ids) or {r["id"] for r in rows} != set(ids):
            raise ValueError("The executable code evaluation lost its pairing")
        models[name] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in rows}
        sources[name] = {"output_sha256": sha(path), "verification": result["verification"]}
    hits = {name: [bool(rows[i]["correct"]) for i in ids] for name, rows in models.items()}
    rng = np.random.default_rng(20261219)
    indexes = rng.integers(0, len(ids), size=(10_000, len(ids)))
    result = {
        "lock_sha256": sha(LOCK), "n": len(ids), "models": sources,
        "executed": {name: sum(values) for name, values in hits.items()},
        "candidate_vs_controls": {
            name: diagnostic.paired(hits[cfg["candidate"]], hits[name], indexes) for name in ALIASES[:2]
        },
        "outcomes": models,
    }
    write_json(SCORES, result)
    print(result["executed"], result["candidate_vs_controls"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("name", nargs="?", choices=ALIASES)
    parser.add_argument("--device", default="cuda:7")
    args = parser.parse_args()
    cfg = read_json(channel.PLAN)
    if args.action == "freeze":
        freeze(cfg)
    elif args.action == "run" and args.name:
        run(cfg, args.name, args.device)
    elif args.action == "report":
        report(cfg)
    else:
        parser.error("run requires a model name")
