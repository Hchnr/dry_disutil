"""Frozen, project-disjoint release split for four existing OLMo checkpoints."""

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.generation import prompt
from drydistill.generation_report import bootstrap
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as counter
from scripts import math_delta_path_protocol as previous
from scripts import math_phase_transfer as phase
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json


DATA = Path("data/diagnostics")
SOURCE = DATA / "gsm1k_scale_bc09569.arrow"
REVISION = "bc09569d09a614b9b530edc7f076fb214ac10493"
SOURCE_SHA = "bf7b848f2badbdcb138d6fbc1f246a1902337ce4c00cc079e4f35baf8ed10764"
FOLDER = REPORTS / "math_delta_gsm1k"
LOCK = FOLDER / "plan.json"
WORK = Path("results/ifeval_fusion/math_delta_gsm1k")
ROLES = ("code", "math31", "directional", "uniform")
BLOCK_SIZE = 240
REPS = 10_000
SEED = 20261219


def historical_prompts():
    inputs = {}
    for filename in ("gsm8k_author_train.jsonl", "gsm8k.jsonl", "gsm_diag.jsonl", "gsmhardv2.jsonl", "probes.jsonl"):
        file = DATA / filename
        payload = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
        inputs[file] = [str(x[k]) for x in payload for k in ("question", "input", "prompt") if isinstance(x.get(k), str)]
    for filename in ("gsm8k.parquet", "math.parquet"):
        file = DATA / filename
        inputs[file] = pq.read_table(file, columns=["question"])["question"].to_pylist()
    file = DATA / "asdiv.xml"
    inputs[file] = [" ".join(p.findtext(k, "") for k in ("Body", "Question"))
                    for p in ElementTree.parse(file).findall(".//Problem")]
    file = DATA / "svamp.json"
    inputs[file] = [f"{x['Body']} {x['Question']}" for x in read_json(file)]
    file = Path("configs/math_branch_transfer.json")
    branch = read_json(file)
    inputs[file] = [row[0] for key in ("fit", "assessment") for row in branch[key]]

    def fields(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("question", "problem", "prompt") and isinstance(v, str):
                    yield v
                elif isinstance(v, (dict, list)):
                    yield from fields(v)
        elif isinstance(obj, list):
            for item in obj:
                yield from fields(item)

    paths = sorted(REPORTS.glob("*lock.json")) + [REPORTS / "math_qk_verified_transfer_selection.json"]
    for file in paths:
        recovered = list(fields(read_json(file)))
        if recovered:
            inputs[file] = recovered
    return inputs


def tokens_with_numbers_masked(tokens):
    return tuple("<number>" if token.isdecimal() else token for token in tokens)


def freeze():
    if LOCK.exists():
        return checked()
    verify(SOURCE, SOURCE_SHA)
    table = pa.ipc.open_stream(pa.memory_map(str(SOURCE))).read_all()
    if table.num_rows != 1205 or set(table.column_names) != {"question", "answer"}:
        raise ValueError("Unexpected upstream GSM1k release contents")
    corpus = historical_prompts()
    prior = {diagnostic.words(q) for questions in corpus.values() for q in questions if q}
    prior.discard(())
    masked = {tokens_with_numbers_masked(seq) for seq in prior}
    prior_grams = set().union(*(diagnostic.grams(t) for t in prior))
    short_prior = {t for t in prior if len(t) < 8}
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tokenizer_path = Path(settings["tokenizer"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    seen, kept, dropped = set(), [], []
    for idx, sample in enumerate(table.to_pylist()):
        q, a = sample["question"], sample["answer"]
        seq = diagnostic.words(q)
        item_id = f"scale-gsm1k-test-{idx:04d}"
        if not seq or type(a) is not int or a < 0:
            raise ValueError(f"Unexpected label or prompt at {item_id}")
        shape = tokens_with_numbers_masked(seq)
        why = []
        if seq in prior:
            why.append("exact_normalized_prior")
        if shape in masked:
            why.append("number_masked_whole_prompt")
        if diagnostic.grams(seq) & prior_grams:
            why.append("shared_prior_8gram")
        if any(seq[st:end] in short_prior for st in range(len(seq)) for end in range(st + 1, min(st + 7, len(seq)) + 1)):
            why.append("prior_short_prompt_contained")
        if shape in seen:
            why.append("internal_number_masked_duplicate")
        if why:
            dropped.append({"id": item_id, "reasons": why})
            continue
        seen.add(shape)
        row = {"task": "gsm_diag", "id": item_id, "question": q, "answer": str(a)}
        text, budget = prompt(row, settings)
        kept.append({"row": row, "input": phase.ids(tokenizer, text), "limit": budget})
    if not kept or len(kept) + len(dropped) != 1205 or {r["limit"] for r in kept} != {512}:
        raise ValueError("Novel cohort or paired generation budget is inconsistent")
    source_files = (SOURCE, diagnostic.LOCK, tokenizer_path, Path(__file__), Path(counter.__file__),
                    Path("src/drydistill/generation.py"), Path("src/drydistill/olmo_decode.py"),
                    Path("src/drydistill/generation_report.py"), previous.LOCK, phase.SOURCE)
    lock = {"dataset": "ScaleAI/gsm1k original test Arrow", "revision": REVISION, "source_sha256": SOURCE_SHA,
            "protocol": "Entire eligible public test, upstream order, 512-token native BF16 greedy, no fitting. Primary correct with finish != length. Secondary original numeric correct and correct with EOS. Paired question bootstrap.",
            "block_size": BLOCK_SIZE, "source_count": 1205, "prior_unique_questions": len(prior),
            "excluded_rows": dropped, "exclusion_counts": dict(Counter(k for r in dropped for k in r["reasons"])),
            "historical_inputs": {str(file): {"questions": len(q), "sha256": sha(file)} for file, q in corpus.items()},
            "source_files": {str(file): sha(file) for file in source_files},
            "model_receipts": {n: sha(previous.receipt(n)) for n in ROLES}, "settings": settings, "cohort": kept,
            "bootstrap_reps": REPS, "bootstrap_seed": SEED}
    FOLDER.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    return lock


def checked():
    plan = read_json(LOCK)
    for path, digest in plan["source_files"].items():
        verify(Path(path), digest)
    for path, item in plan["historical_inputs"].items():
        verify(Path(path), item["sha256"])
    for name in ROLES:
        verify(previous.receipt(name), plan["model_receipts"][name])
    return plan


def model_weights(name):
    if name in ROLES[:2]:
        return read_json(phase.SOURCE)["sources"][name]["verified_weights_sha256"]
    weights = read_json(previous.receipt(name))
    verify(previous.LOCK, weights["lock_sha256"])
    return weights["shards"]


def model_result(name):
    return WORK / f"holdout_{name}.json"


def checked_result(path, name, plan_digest, model_digest, cohort):
    item = read_json(path)
    if (item["role"], item["plan_sha256"], item["model_sha256"]) != (name, plan_digest, model_digest):
        raise ValueError(f"Unpaired output metadata at {path}")
    rows = item["rows"]
    if len(rows) != len(cohort) or {r["id"] for r in rows} != {r["row"]["id"] for r in cohort}:
        raise ValueError(f"The scored question list differs from the fixed split at {path}")
    return item


@torch.inference_mode()
def evaluate(name, device):
    lock = checked()
    plan_digest, model_digest = sha(LOCK), lock["model_receipts"][name]
    output = model_result(name)
    if output.exists():
        checked_result(output, name, plan_digest, model_digest, lock["cohort"])
        return
    state = WORK / name
    state.mkdir(parents=True, exist_ok=True)
    folder = previous.receipt(name).parent
    for leaf, digest in model_weights(name).items():
        verify(folder / leaf, digest)
    torch.set_num_threads(6)
    torch.cuda.set_device(device)
    model, info = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, attn_implementation="sdpa", device_map={"": device}, output_loading_info=True)
    if (any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
            or sum(w.numel() for w in model.parameters()) != 7_298_011_136):
        raise ValueError("Native checkpoint failed strict reload or did not preserve equal physical size")
    model.eval()
    tokenizer = Tokenizer.from_file(lock["settings"]["tokenizer"])
    meta = {"role": name, "plan_sha256": plan_digest, "model_sha256": model_digest}
    full = []
    for start in range(0, len(lock["cohort"]), lock["block_size"]):
        subset = lock["cohort"][start:start + lock["block_size"]]
        block_path = state / f"block_{start:04d}.json"
        if not block_path.exists():
            begun = time.perf_counter()
            rows, preflight = counter.generate(model, subset, tokenizer, lock["settings"])
            if not all(preflight["top1"]):
                raise ValueError("Native CUDA graph failed its frozen top-1 preflight")
            write_json(block_path, meta | {"preflight": preflight, "rows": rows,
                       "wall_seconds": time.perf_counter() - begun, "device": device})
            gc.collect()
            torch.cuda.empty_cache()
        full.append(checked_result(block_path, name, plan_digest, model_digest, subset))
        print(name, start + len(subset), "/", len(lock["cohort"]), full[-1]["wall_seconds"], flush=True)
    write_json(output, meta | {"rows": [r for block in full for r in block["rows"]],
        "blocks": [{k: block[k] for k in ("preflight", "wall_seconds", "device")} for block in full]})
    print(name, sha(output), flush=True)


def score():
    lock = checked()
    ids = [x["row"]["id"] for x in lock["cohort"]]
    outputs = [checked_result(model_result(n), n, sha(LOCK), lock["model_receipts"][n], lock["cohort"]) for n in ROLES]
    ordered = [{x["id"]: x for x in m["rows"]} for m in outputs]
    result = {"plan_sha256": sha(LOCK), "question_count": len(ids),
              "scored_sources": {n: sha(model_result(n)) for n in ROLES}, "scores": {},
              "finish_counts": {n: dict(Counter(x["finish"] for x in m["rows"])) for n, m in zip(ROLES, outputs, strict=True)}}
    for metric in ("raw", "completed", "eos"):
        rows = np.asarray([[x[i]["correct"] and (metric == "raw" or
            (x[i]["finish"] != "length" if metric == "completed" else x[i]["finish"] == "eos"))
            for i in ids] for x in ordered], dtype=np.float64)
        point, sample = bootstrap({"metric": rows}, lock["bootstrap_reps"], lock["bootstrap_seed"])
        values, draws = point["metric"], sample["metric"]
        contrast = {}
        for name, idx in (("code", 0), ("math31", 1), ("uniform", 3)):
            contrast[name] = {"difference_pp": float(values[2] - values[idx]),
                "paired_95_pp": np.quantile(draws[2] - draws[idx], [.025, .975]).tolist(),
                "gains": int((rows[2] > rows[idx]).sum()), "losses": int((rows[2] < rows[idx]).sum())}
        contrast["best_teacher"] = {"difference_pp": float(values[2] - values[:2].max()),
            "paired_95_pp": np.quantile(draws[2] - draws[:2].max(0), [.025, .975]).tolist()}
        result["scores"][metric] = {"correct": dict(zip(ROLES, rows.sum(1).astype(int).tolist(), strict=True)),
            "percent": dict(zip(ROLES, values.tolist(), strict=True)), "directional_vs": contrast}
    write_json(FOLDER / "scores.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate", "score"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        frozen = freeze()
        print(sha(LOCK), len(frozen["cohort"]), frozen["exclusion_counts"], flush=True)
    elif args.action == "score":
        score()
    elif args.role:
        evaluate(args.role, args.device)
    else:
        parser.error("evaluate requires --role")
