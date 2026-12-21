"""Confirm both frozen Q/K exchanges on the original canonical SDPA code panel."""

import argparse
import fcntl
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from scripts import eval_olmo3_kl_budget_fresh_holdout as cohort
from scripts import eval_olmo3_qk_stagewise_sdpa as canonical
from scripts.ifeval_run import sha, verify, write_json


ROOT = cohort.base.REPORT / "physical_compression_transfer_action_exchange"
REPORT = ROOT / "canonical_sdpa_code_confirmation"
WORK = cohort.base.WORK / ROOT.name / REPORT.name
LOCK = REPORT / "protocol.json"
ORIGINAL = Path("reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget/"
                "frozen_generation_supplement/canonical_sdpa")
ORIGINAL_LOCK = ORIGINAL / "protocol.json"
ORIGINAL_SHA = "62bf588769dec212d77d9ce49fb182d3d8e3cb1bc3222b624cac8328de6cea32"
CANDIDATES = ("action_exchange", "local_kl_exchange")
BASELINES = ("gain_weighted_20480", "kl_budget", "interp75")
CONTRASTS = [(candidate, baseline) for candidate in CANDIDATES for baseline in BASELINES]
CONTRASTS += [CANDIDATES]
PARAMETERS = 6_933_386_752


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_rows(raw, cases, settings):
    rows = raw["rows"]
    if [row["id"] for row in rows] != [case["id"] for case in cases]:
        raise ValueError("Generated rows must match the complete frozen order")
    for row in rows:
        tokens = row["tokens"]
        if (row["finish"] not in {"eos", "length"}
                or (row["finish"] == "length" and len(tokens) != settings["cap"])
                or (row["finish"] == "eos" and len(tokens) >= settings["cap"])
                or set(tokens).intersection(settings["stops"])
                or row["strict"] != (row["correct"] and row["finish"] == "eos")):
            raise ValueError(f"Invalid stored score or finish for {row['id']}")
    return rows


def cases_for(settings):
    verify(cohort.CASES, settings["case_sha256"])
    cases = read(cohort.CASES)["code"]
    ids = [row["id"] for row in cases]
    if (len(cases) != settings["n"] or len(set(ids)) != len(ids)
            or cohort.apps.serial_hash(ids) != settings["ids_sha256"]
            or cohort.apps.serial_hash([row["input_ids"] for row in cases]) != settings["input_ids_sha256"]):
        raise ValueError("Code cases differ from the original canonical SDPA panel")
    return cases


def original_receipt(role, original, cases, settings):
    receipt_path = ORIGINAL / f"{role}_code_completion.json"
    receipt = read(receipt_path)
    raw_path = Path(receipt["raw_path"])
    verify(raw_path, receipt["raw_sha256"])
    scores = read(ORIGINAL / f"{role}_scores.json")
    raw = read(raw_path)
    if (any(record["protocol_sha256"] != ORIGINAL_SHA for record in (receipt, raw, scores))
            or receipt["role"] != role or raw["role"] != role or receipt["domain"] != "code"
            or raw["domain"] != "code" or receipt["n"] != len(cases)
            or receipt["parameters"] != original["parameters"][role]):
        raise ValueError(f"Original run identity changed for {role}")
    rows = verify_rows(raw, cases, settings)
    recorded = scores["domains"]["code"]
    if (recorded["sha256"] != receipt["raw_sha256"] or recorded["n"] != len(rows)
            or recorded["strict"] != sum(row["strict"] for row in rows)
            or recorded["correct"] != sum(row["correct"] for row in rows)
            or recorded["eos"] != sum(row["finish"] == "eos" for row in rows)):
        raise ValueError(f"Original score receipt changed for {role}")
    return receipt | {"receipt_path": str(receipt_path), "receipt_sha256": sha(receipt_path)}


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan

    verify(ORIGINAL_LOCK, ORIGINAL_SHA)
    original = read(ORIGINAL_LOCK)
    for pinned in (Path(canonical.__file__), cohort.CASES):
        verify(pinned, original["pins"][str(pinned)])
    settings = {
        "batch": original["batch"],
        "cap": original["caps"]["code"],
        "stops": original["stops"],
        "n": original["sizes"]["code"],
        "case_sha256": original["case_sha256"],
        "ids_sha256": original["ids_sha256"]["code"],
        "input_ids_sha256": original["input_ids_sha256"]["code"],
    }
    if (settings["batch"], settings["cap"], settings["stops"], settings["n"]) != (8, 1536, [100257, 100265], 36):
        raise ValueError("Unexpected original canonical SDPA code settings")
    cases = cases_for(settings)

    construct_path = ROOT / "protocol.json"
    construct = read(construct_path)
    histories = construct["histories"]
    construction_cases = [case for rows in construct["cases"].values() for case in rows] + histories
    if ({case["id"] for case in cases} & {case["id"] for case in construction_cases}
            or {tuple(case["input_ids"]) for case in cases}
            & {tuple(case["input_ids"]) for case in construct["cases"]["code"]}):
        raise ValueError("Confirmation inputs overlap archived development")
    models = {}
    pins = [
        Path(__file__), ORIGINAL_LOCK, cohort.CASES, Path(canonical.__file__),
        Path(cohort.base.__file__), Path("src/drydistill/olmo_rope.py"),
        Path("src/drydistill/code_test.py"), Path("src/drydistill/olmo_vocab_paired_parent.py"),
        construct_path, ROOT / "exchanges.json",
    ]
    verify(Path(original["models"][BASELINES[0]]["receipt"]),
           construct["pins"][original["models"][BASELINES[0]]["receipt"]])
    if construct["baseline"]["files"] != original["models"][BASELINES[0]]["files"]:
        raise ValueError("The exchanges must start from the original gain-weighted checkpoint")
    tokenizer_sha = original["models"][BASELINES[0]]["files"]["tokenizer.json"]
    for role in CANDIDATES:
        path = ROOT / f"{role}.json"
        model = read(path)
        verify(construct_path, model["protocol_sha256"])
        verify(ROOT / "exchanges.json", model["selected_masks_sha256"])
        if (model["parameters"] != PARAMETERS or model["files"]["tokenizer.json"] != tokenizer_sha
                or model["archived_validation_used_for_masks"] or model["gradient_updates"]):
            raise ValueError(f"Unexpected fitted checkpoint metadata for {role}")
        models[role] = model
        pins.append(path)

    baselines = {role: original_receipt(role, original, cases, settings) for role in BASELINES}
    for role, receipt in baselines.items():
        pins += [Path(receipt["receipt_path"]), Path(receipt["raw_path"]), ORIGINAL / f"{role}_scores.json"]

    plan = {
        "kind": "post-development fixed-candidate code-only confirmation",
        "scope": "Both precommitted exchanges, all original canonical code cases, no checkpoint selection. "
                 "Archived baseline generations are reused. Construction receipts list only archived development histories.",
        "protocol_sha256_original_canonical_sdpa": ORIGINAL_SHA,
        "backend": "Native Transformers BF16 SDPA, layered RoPE, static left-padded batches and greedy cached decoding.",
        "settings": settings,
        "inference": {
            "seed": original["inference"]["seed"],
            "draws": original["inference"]["draws"],
            "preceding_math_sample_size": original["sizes"]["math"],
            "interval": original["inference"]["interval"],
            "contrasts": [list(pair) for pair in CONTRASTS],
        },
        "models": models,
        "baselines": baselines,
        "versions": {package: version(package) for package in ("torch", "transformers", "tokenizers", "numpy")},
        "pins": {str(path): sha(path) for path in pins},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def generate(plan, role, device):
    spec = plan["models"][role]
    path = Path(spec["path"])
    for name, digest in spec["files"].items():
        verify(path / name, digest)
    model = load_paired_parent_vocab(path, device)
    if (sum(parameter.numel() for parameter in model.parameters()) != spec["parameters"]
            or model.dtype != torch.bfloat16 or model.config._attn_implementation != "sdpa"):
        raise ValueError(f"Wrong canonical model, dtype, or attention backend for {role}")

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    pad = model.config.pad_token_id
    if pad is None:
        raise ValueError("Expected the original configured padding token")
    settings = plan["settings"]
    cases = cases_for(settings)
    stops = set(settings["stops"])
    config = GenerationConfig(max_new_tokens=settings["cap"], do_sample=False,
                              pad_token_id=pad, eos_token_id=sorted(stops), use_cache=True)
    rows = []
    with olmo_layer_rope(model):
        for start in range(0, len(cases), settings["batch"]):
            part = cases[start:start + settings["batch"]]
            width = max(len(row["input_ids"]) for row in part)
            prefixes = []
            valid = []
            for row in part:
                ids = row["input_ids"]
                if tokenizer.encode(row["prompt"], add_special_tokens=False).ids != ids:
                    raise ValueError(f"Native tokenizer changed the frozen prompt for {row['id']}")
                offset = width - len(ids)
                prefixes.append([pad] * offset + ids)
                valid.append([0] * offset + [1] * len(ids))
            generated = model.generate(input_ids=torch.tensor(prefixes, device=device),
                                       attention_mask=torch.tensor(valid, device=device),
                                       generation_config=config).tolist()
            for row, words, prefix in zip(part, generated, prefixes, strict=True):
                if words[:width] != prefix:
                    raise ValueError(f"Canonical runtime did not preserve prompt for {row['id']}")
                suffix = words[width:]
                stop = next((index for index, token in enumerate(suffix) if token in stops), None)
                finish = "eos" if stop is not None else "length"
                tokens = suffix[:stop]
                correct, detail = canonical.core.panel.score(
                    "code", row, tokenizer.decode(tokens, skip_special_tokens=False))
                rows.append({"id": row["id"], "tokens": tokens, "finish": finish, "correct": correct,
                             "strict": correct and finish == "eos", "score": detail})
            print(role, "code", len(rows), flush=True)
    return rows


def run(plan, role, gpu):
    raw_path = WORK / f"{role}_code.json"
    receipt_path = REPORT / f"{role}_code_completion.json"
    cases = cases_for(plan["settings"])
    if raw_path.exists():
        raw = read(raw_path)
        if raw["protocol_sha256"] != sha(LOCK) or raw["role"] != role or raw["domain"] != "code":
            raise ValueError("Cannot resume from a different role or protocol")
        verify_rows(raw, cases, plan["settings"])
    else:
        lease_path = cohort.base.WORK.parent / f"cuda{gpu}.lease"
        with lease_path.open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            rows = generate(plan, role, torch.device(f"cuda:{gpu}"))
            raw = {"protocol_sha256": sha(LOCK), "role": role, "domain": "code", "gpu": gpu, "rows": rows}
            verify_rows(raw, cases, plan["settings"])
            cohort.held.reserved.write_private(raw_path, raw)
    write_json(receipt_path, {
        "protocol_sha256": sha(LOCK), "role": role, "domain": "code", "n": len(raw["rows"]),
        "gpu": raw["gpu"], "raw_path": str(raw_path), "raw_sha256": sha(raw_path),
        "checkpoint_receipt_sha256": plan["pins"][str(ROOT / f"{role}.json")],
        "parameters": plan["models"][role]["parameters"],
    })


def summarize(plan):
    settings = plan["settings"]
    cases = cases_for(settings)
    ids = [case["id"] for case in cases]
    receipts = dict(plan["baselines"])
    for role in CANDIDATES:
        receipt = read(REPORT / f"{role}_code_completion.json")
        if (receipt["protocol_sha256"] != sha(LOCK) or receipt["role"] != role
                or receipt["domain"] != "code" or receipt["n"] != len(cases)
                or receipt["parameters"] != plan["models"][role]["parameters"]
                or receipt["checkpoint_receipt_sha256"] != plan["pins"][str(ROOT / f"{role}.json")]):
            raise ValueError(f"Invalid confirmation receipt for {role}")
        receipts[role] = receipt

    runs = {}
    for role, receipt in receipts.items():
        raw_path = Path(receipt["raw_path"])
        verify(raw_path, receipt["raw_sha256"])
        raw = read(raw_path)
        if raw["role"] != role or raw["domain"] != "code" or raw["protocol_sha256"] != receipt["protocol_sha256"]:
            raise ValueError(f"Wrong raw identity for {role}")
        runs[role] = verify_rows(raw, cases, settings)

    inference = plan["inference"]
    rng = np.random.default_rng(inference["seed"])
    # Advance over the original report's math draws without reading any math cases or outcomes.
    math_size = inference["preceding_math_sample_size"]
    rng.integers(0, math_size, (inference["draws"], math_size))
    draws = rng.integers(0, len(ids), (inference["draws"], len(ids)))
    contrasts = {}
    for candidate, reference in inference["contrasts"]:
        pairs = list(zip(runs[candidate], runs[reference], strict=True))
        same = [(a["tokens"], a["finish"]) == (b["tokens"], b["finish"]) for a, b in pairs]
        if any(equal and a["correct"] != b["correct"] for equal, (a, b) in zip(same, pairs, strict=True)):
            raise ValueError("Identical outputs received different grades")
        diff = np.array([int(a["strict"]) - int(b["strict"]) for a, b in pairs])
        contrasts[f"{candidate}_minus_{reference}"] = {
            "paired_strict": cohort.held.interval(diff, draws),
            "exact_sequence_and_finish_matches": sum(same),
            "wins": [key for key, value in zip(ids, diff, strict=True) if value == 1],
            "losses": [key for key, value in zip(ids, diff, strict=True) if value == -1],
        }
    counts = {
        role: {"n": len(rows), "strict": sum(row["strict"] for row in rows),
               "correct": sum(row["correct"] for row in rows), "eos": sum(row["finish"] == "eos" for row in rows)}
        for role, rows in runs.items()
    }
    write_json(REPORT / "paired.json", {
        "protocol_sha256": sha(LOCK), "kind": plan["kind"], "domain": "code", "scope": plan["scope"],
        "baseline_protocol_sha256": ORIGINAL_SHA, "counts": counts, "contrasts": contrasts, "raw_receipts": receipts,
    })
    print("strict code", {role: result["strict"] for role, result in counts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", *CANDIDATES, "summarize"))
    parser.add_argument("--gpu", type=int, choices=(0, 3), default=0)
    options = parser.parse_args()
    frozen = freeze()
    if options.operation in CANDIDATES:
        run(frozen, options.operation, options.gpu)
    elif options.operation == "summarize":
        summarize(frozen)
    else:
        print("Frozen code-only confirmation", sha(LOCK), flush=True)
