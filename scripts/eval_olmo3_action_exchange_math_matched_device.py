"""Rerun the unchanged gain-weighted baseline on each exchange's math device."""

import argparse
import fcntl
from importlib.metadata import version
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_qk_stagewise_sdpa as canonical
from scripts import olmo3_qk_action_exchange as exchange
from scripts.ifeval_run import sha, verify, write_json


REPORT = exchange.REPORT / "math_matched_device"
WORK = exchange.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
PRIMARY = exchange.core.panel.LOCK
BASELINE = exchange.BASELINE
REPAIR_REPORT = exchange.weight.REPORT / "o31_closed_code_repair"
REPAIR_WORK = exchange.weight.WORK / REPAIR_REPORT.name
DEVICES = {"action_exchange": 1, "local_kl_exchange": 2}
SEED = 198041
DRAWS = 10_000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def counts(rows):
    return {"n": len(rows), "strict": sum(row["strict"] for row in rows),
            "correct": sum(row["correct"] for row in rows), "eos": sum(row["finish"] == "eos" for row in rows)}


def verified_rows(raw_path, protocol_sha, settings):
    raw = read(raw_path)
    if raw["protocol_sha256"] != protocol_sha:
        raise ValueError(f"Wrong generation protocol for {raw_path}")
    rows = raw["rows"]
    if [row["id"] for row in rows] != [case["id"] for case in settings["cases"]]:
        raise ValueError(f"Wrong frozen math order or coverage for {raw_path}")
    for row in rows:
        tokens = row["tokens"]
        if (row["finish"] not in {"eos", "length"}
                or (row["finish"] == "length" and len(tokens) != settings["cap"])
                or (row["finish"] == "eos" and len(tokens) >= settings["cap"])
                or set(tokens).intersection(settings["stops"])
                or row["strict"] != (row["correct"] and row["finish"] == "eos")):
            raise ValueError(f"Invalid stop or strict score for {row['id']} in {raw_path}")
    return rows


def archived_receipt(report, work, role, gpu, device_source, settings):
    lock = report / "protocol.json"
    lock_sha = sha(lock)
    score_path = report / f"{role}_scores.json"
    raw_path = work / f"{role}_math.json"
    scores = read(score_path)
    if scores["protocol_sha256"] != lock_sha:
        raise ValueError(f"Wrong score receipt protocol for {role} GPU{gpu}")
    metric = scores["domains"]["math"]
    verify(raw_path, metric["sha256"])
    if counts(verified_rows(raw_path, lock_sha, settings)) != {k: v for k, v in metric.items() if k != "sha256"}:
        raise ValueError(f"Archived math totals changed for {role} GPU{gpu}")
    return {
        "role": role, "gpu": gpu, "device_source": device_source,
        "protocol_sha256": lock_sha, "raw_path": str(raw_path), "raw_sha256": metric["sha256"],
        "score_path": str(score_path), "score_sha256": sha(score_path),
    }


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan

    root = read(exchange.LOCK)
    repair_lock = REPAIR_REPORT / "protocol.json"
    repair = read(repair_lock)
    verify(PRIMARY, root["pins"][str(PRIMARY)])
    canonical_path = Path(canonical.__file__)
    for protocol in (root, repair):
        verify(canonical_path, protocol["pins"][str(canonical_path)])
    primary = read(PRIMARY)
    settings = {"cases": primary["rows"]["math"], "batch": primary["batch"], "cap": primary["caps"]["math"],
                "stops": primary["stops"]}
    for protocol in (root, repair):
        if (protocol["cases"]["math"], protocol["batch"], protocol["caps"]["math"], protocol["stops"]) != (
                settings["cases"], settings["batch"], settings["cap"], settings["stops"]):
            raise ValueError("Archived canonical settings disagree with the original math fixture")
    if (len(settings["cases"]), settings["batch"], settings["cap"], settings["stops"]) != (
            16, 8, 2048, [100257, 100265]):
        raise ValueError("Unexpected frozen 16-question math fixture")

    model = root["baseline"]
    source_receipt = exchange.weight.REPORT / f"{BASELINE}.json"
    verify(source_receipt, root["pins"][str(source_receipt)])
    if model != read(source_receipt) or model != repair["models"][BASELINE] or model["parameters"] != 6_933_386_752:
        raise ValueError("The archived A/A runs must load the same unchanged checkpoint")
    if repair["arm_gpu"][BASELINE] != 7:
        raise ValueError("Unexpected archived repair baseline device")

    archives = {}
    pins = [Path(__file__), canonical_path, PRIMARY, exchange.LOCK, repair_lock, source_receipt,
            Path(exchange.core.panel.__file__), Path("src/drydistill/olmo_rope.py"),
            Path("src/drydistill/olmo_vocab_paired_parent.py")]
    for role, gpu in DEVICES.items():
        path = exchange.REPORT / f"{role}.json"
        candidate = read(path)
        verify(exchange.LOCK, candidate["protocol_sha256"])
        if (candidate["parameters"] != model["parameters"]
                or candidate["files"]["tokenizer.json"] != model["files"]["tokenizer.json"]):
            raise ValueError(f"Unexpected candidate receipt for {role}")
        key = f"{role}_gpu{gpu}"
        archives[key] = archived_receipt(exchange.REPORT, exchange.WORK, role, gpu,
                                         "original action-exchange job owner", settings)
        archives[key]["checkpoint_receipt_sha256"] = sha(path)
        pins.append(path)

    archives["baseline_gpu3"] = archived_receipt(exchange.REPORT, exchange.WORK, BASELINE, 3,
                                                  "original action-exchange job owner", settings)
    archives["baseline_gpu7"] = archived_receipt(REPAIR_REPORT, REPAIR_WORK, BASELINE, 7,
                                                  "repair protocol arm_gpu", settings)
    for receipt in archives.values():
        pins.extend(Path(receipt[key]) for key in ("score_path", "raw_path"))

    plan = {
        "kind": "same-device candidate-to-baseline exposed math comparison and same-weights A/A across devices",
        "scope": "All 16 original exposed math cases in exact frozen order. No selection.",
        "settings": settings, "baseline": model, "archives": archives,
        "devices": DEVICES, "inference": {"seed": SEED, "draws": DRAWS, "coverage": "paired percentile 95%"},
        "runtime": {name: version(name) for name in ("torch", "transformers", "tokenizers", "numpy")},
        "pins": {str(path): sha(path) for path in pins},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def generate(plan, device):
    spec = plan["baseline"]
    path = Path(spec["path"])
    for name, digest in spec["files"].items():
        verify(path / name, digest)
    model = canonical.core.load_paired_parent_vocab(path, device)
    if (sum(parameter.numel() for parameter in model.parameters()) != spec["parameters"]
            or model.dtype != torch.bfloat16 or model.config._attn_implementation != "sdpa"):
        raise ValueError("Wrong frozen model, dtype, or canonical SDPA backend")

    settings = plan["settings"]
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    pad = model.config.pad_token_id
    if pad is None:
        raise ValueError("Expected the original configured padding token")
    stops = set(settings["stops"])
    config = GenerationConfig(max_new_tokens=settings["cap"], do_sample=False,
                              pad_token_id=pad, eos_token_id=sorted(stops), use_cache=True)
    rows = []
    with olmo_layer_rope(model):
        cases = settings["cases"]
        for start in range(0, len(cases), settings["batch"]):
            part = cases[start:start + settings["batch"]]
            width = max(len(row["input_ids"]) for row in part)
            prefixes = []
            valid = []
            for row in part:
                ids = row["input_ids"]
                if tokenizer.encode(row["prompt"], add_special_tokens=False).ids != ids:
                    raise ValueError(f"Native tokenizer changed frozen prompt {row['id']}")
                offset = width - len(ids)
                prefixes.append([pad] * offset + ids)
                valid.append([0] * offset + [1] * len(ids))
            generated = model.generate(input_ids=torch.tensor(prefixes, device=device),
                                       attention_mask=torch.tensor(valid, device=device),
                                       generation_config=config).tolist()
            for row, words, prefix in zip(part, generated, prefixes, strict=True):
                if words[:width] != prefix:
                    raise ValueError(f"Canonical runtime changed actual prompt {row['id']}")
                suffix = words[width:]
                stop = next((index for index, token in enumerate(suffix) if token in stops), None)
                finish = "eos" if stop is not None else "length"
                tokens = suffix[:stop]
                correct, detail = canonical.core.panel.score(
                    "math", row, tokenizer.decode(tokens, skip_special_tokens=False))
                rows.append({"id": row["id"], "tokens": tokens, "finish": finish, "correct": correct,
                             "strict": correct and finish == "eos", "score": detail})
            print(f"GPU{device.index} baseline math {len(rows)}/{len(cases)}", flush=True)
    return rows


def run(plan, gpu):
    raw_path = WORK / f"baseline_gpu{gpu}_math.json"
    if not raw_path.exists():
        lease_path = exchange.core.panel.WORK.parent / f"cuda{gpu}.lease"
        with lease_path.open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{gpu}")
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            properties = torch.cuda.get_device_properties(gpu)
            device_info = {"gpu": gpu, "name": properties.name, "uuid": str(properties.uuid),
                           "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
                           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
            print(f"GPU{gpu} starting {BASELINE} on {properties.name}", flush=True)
            rows = generate(plan, device)
            write_json(raw_path, {"protocol_sha256": sha(LOCK), "role": BASELINE, "device": device_info, "rows": rows})
    raw = read(raw_path)
    if raw["role"] != BASELINE or raw["device"]["gpu"] != gpu:
        raise ValueError("New baseline has wrong role or device")
    rows = verified_rows(raw_path, sha(LOCK), plan["settings"])
    write_json(REPORT / f"baseline_gpu{gpu}_completion.json", {
        "protocol_sha256": sha(LOCK), "role": BASELINE, "gpu": gpu, "device_source": "this run under CUDA lease",
        "raw_path": str(raw_path), "raw_sha256": sha(raw_path), "counts": counts(rows), "device": raw["device"],
    })


def pair(first, second, draws):
    sequence_matches, finish_matches, strict_matches, score_matches = 0, 0, 0, 0
    shared_prefixes, changes, gains, losses = [], [], [], []
    for a, b in zip(first, second, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Cannot pair different questions")
        same_sequence = a["tokens"] == b["tokens"]
        same_finish = a["finish"] == b["finish"]
        sequence_matches += same_sequence and same_finish
        finish_matches += same_finish
        strict_matches += a["strict"] == b["strict"]
        score_matches += a["score"] == b["score"]
        if same_sequence and same_finish and (a["correct"], a["score"]) != (b["correct"], b["score"]):
            raise ValueError("Identical outputs received different grades")
        shared_prefixes.append(next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y),
                                    min(len(a["tokens"]), len(b["tokens"]))))
        diff = (int(a["strict"]) - int(b["strict"]))*100
        changes.append(diff)
        if diff > 0:
            gains.append(a["id"])
        elif diff < 0:
            losses.append(a["id"])
    delta = np.array(changes)
    return {
        "delta_pp": float(delta.mean()), "paired_95ci_pp": np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
        "wins": gains, "losses": losses, "exact_tokens_and_finish": sequence_matches, "same_finish": finish_matches,
        "same_strict": strict_matches, "same_extracted_score": score_matches,
        "median_shared_generated_prefix_tokens": float(np.median(shared_prefixes)),
    }


def summarize(plan):
    receipts = dict(plan["archives"])
    for gpu in DEVICES.values():
        receipt = read(REPORT / f"baseline_gpu{gpu}_completion.json")
        if receipt["protocol_sha256"] != sha(LOCK) or receipt["role"] != BASELINE or receipt["gpu"] != gpu:
            raise ValueError("Wrong matched baseline receipt")
        receipts[f"baseline_gpu{gpu}"] = receipt
    runs = {}
    for name, receipt in receipts.items():
        path = Path(receipt["raw_path"])
        verify(path, receipt["raw_sha256"])
        runs[name] = verified_rows(path, receipt["protocol_sha256"], plan["settings"])
    n = len(plan["settings"]["cases"])
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    matched = {f"{role}_minus_baseline_gpu{gpu}": pair(runs[f"{role}_gpu{gpu}"], runs[f"baseline_gpu{gpu}"], draws)
               for role, gpu in DEVICES.items()}
    devices = (1, 2, 3, 7)
    aa = {f"gpu{first}_minus_gpu{second}": pair(runs[f"baseline_gpu{first}"], runs[f"baseline_gpu{second}"], draws)
          for first, second in combinations(devices, 2)}
    by_case = list(zip(*(runs[f"baseline_gpu{gpu}"] for gpu in devices), strict=True))
    sensitivity = {
        "n": n,
        "different_tokens_or_finish_on_any_device": sum(
            len({(tuple(row["tokens"]), row["finish"]) for row in rows}) > 1 for rows in by_case),
        "different_finish_on_any_device": sum(len({row["finish"] for row in rows}) > 1 for rows in by_case),
        "different_strict_on_any_device": sum(len({row["strict"] for row in rows}) > 1 for rows in by_case),
        "different_extracted_score_on_any_device": sum(len({row["score"] for row in rows}) > 1 for rows in by_case),
    }
    write_json(REPORT / "paired.json", {
        "protocol_sha256": sha(LOCK), "kind": plan["kind"], "domain": "math", "n": n,
        "counts": {name: counts(rows) for name, rows in runs.items()}, "candidate_vs_same_device_baseline": matched,
        "same_weights_aa_across_devices": aa, "baseline_device_sensitivity": sensitivity, "raw_receipts": receipts,
    })
    print("same-device pairs", matched, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "run", "summarize"))
    parser.add_argument("--gpu", type=int, choices=(1, 2))
    options = parser.parse_args()
    if options.operation == "run" and options.gpu is None:
        parser.error("--gpu 1 or 2 is required to run")
    plan = freeze()
    if options.operation == "run":
        run(plan, options.gpu)
    elif options.operation == "summarize":
        summarize(plan)
    else:
        print("Frozen matched-device math", sha(LOCK), flush=True)
