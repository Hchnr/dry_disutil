"""Test per-row magnitude restoration at fixed original-vocabulary compression."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import (
    ANCHOR,
    BATCH,
    CHUNK,
    RAW,
    TEACHER,
    TEMP,
    host,
    read,
    result_row,
    seal,
)
from eval_olmo_vocab_tail_sides import ROOT as PRIOR
from eval_olmo_vocab_tail_sides import WORK as PRIOR_WORK
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_anchored_ffn import old_c4_hosts_and_texts
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail

ROOT = PRIOR.with_name("olmo3_vocab_tail_radius")
WORK = TEMP / ROOT.name
OLD = PRIOR_WORK / "input"
LOCK = ROOT / "plan.json"
ARMS = ("row", "pooled")
REFERENCES = ("old", "teacher")
BASIS = "model.embed_tokens.basis"
COEFFICIENTS = "model.embed_tokens.coefficients"
WORD = "model.safetensors"
SEED, WINDOW, FRESH = 2026121941, 1536, 96
REUSED = ("pg19", "c4")


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed {path}")


def select(tokenizer):
    hosts, texts, refs = old_c4_hosts_and_texts()
    exclusions = [(PRIOR / "plan.json", ("fresh", "records"))]
    for name, keys in (
        ("qwen15b_rank512_fisher", ("fresh_c4", "records")),
        ("qwen15b_rank512_causal_vocab", ("documents",)),
        ("qwen15b_rank512_target_pca", ("fresh_c4_shard07", "records")),
        ("qwen15b_rank512_web_exchange", ("new_web", "train_records")),
        ("qwen15b_rank512_web_exchange", ("new_web", "blind_records")),
    ):
        exclusions.append((ROOT.with_name(name) / "plan.json", keys))
    for file, keys in exclusions:
        refs[str(file)] = digest(file)
        records = read(file)
        for key in keys:
            records = records[key]
        for record in records:
            hosts.add(record["host"])
            texts.add(record.get("text_sha256") or record.get("source_text_sha256"))
    previous = len(hosts)
    with gzip.open(RAW, "rt", encoding="utf-8") as file:
        documents = [(i, json.loads(line)) for i, line in enumerate(file)]
    documents.sort(key=lambda r: hashlib.sha256(f"olmo-input-radius-test-20261219/{r[0]}".encode()).digest())
    chosen = []
    for index, row in documents:
        domain = host(row)
        text_sha = hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or text_sha in texts:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) < 1024:
            continue
        hosts.add(domain)
        texts.add(text_sha)
        chosen.append({"id": f"olmo-radius-c4-validation07-{index:06d}", "host": domain,
                       "text_sha256": text_sha, "ids": ids})
        if len(chosen) == FRESH:
            break
    if len(chosen) != FRESH:
        raise ValueError("Insufficient independent C4 documents")
    return {"records": chosen, "prior_excluded_hosts": previous, "source_sha256": digest(RAW)}, refs


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    parent = read(PRIOR / "plan.json")
    old = read(PRIOR / "input.json")
    if old["plan_sha256"] != digest(PRIOR / "plan.json") or old["tokenizer_sha256"] != digest(OLD / "tokenizer.json"):
        raise ValueError("Unexpected source input-only representation")
    layout = read(OLD / "mapping.json")["logical_rows"]
    selected = parent["selected_ids"]
    full = len(layout) - len(selected)
    if [layout[i] - full for i in selected] != list(range(len(selected))):
        raise ValueError("Embeddings do not use the sorted frozen physical row order")
    fresh, refs = select(Tokenizer.from_file(str(OLD / "tokenizer.json")))
    pins = [
        Path(__file__), Path("src/drydistill/olmo_vocab_tail.py"), Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_rope.py"), PRIOR / "input.json", PRIOR / "decision.json",
        PRIOR / "teacher_source_audit.json", PRIOR / "layout_audit.json", OLD / "tokenizer.json",
        *(Path(spec["dir"]) / f"{spec['task']}.jsonl" for spec in parent["language"].values()),
    ]
    known = {role: str(PRIOR_WORK / f"language_{role if role == 'teacher' else 'input'}.json")
             for role in REFERENCES}
    pins += list(map(Path, known.values()))
    plan = {
        "source_file_sha256": old["weight_sha256"], "source_layout_sha256": old["mapping_sha256"],
        "exact_anchor_sha256": parent["source_weights_sha256"],
        "selected_ids": selected, "rank": parent["rank"], "physical_parameters": old["parameters"],
        "dense_parameters": parent["parameters"]["teacher"],
        "language": parent["language"], "fresh": fresh, "old_records": known,
        "settings": {"bootstrap": 10_000, "seed": SEED, "batch": BATCH, "chunk": CHUNK},
        "method": {"row": "scale each physical BF16 coefficient row by exact / old reconstructed L2 norm",
                   "pooled": "apply one global multiplier, matching the pooled squared embedding norm on the same set",
                   "rules": "Both use fixed, unchanged BF16 basis and physical row set. Determine norms from weight rows "
                            "in one deterministic BF16 reconstruction. Apply the scale in float32 and round coefficients once. "
                            "No sample, teacher forward, backward or tuning is used to construct either artifact."},
        "gate": {"teacher_upper": 2, "fresh_old_upper_strictly_below": 0,
                 "original_core_only_if_pass": True},
        "pins": refs | {str(p): digest(p) for p in pins},
    }
    return seal(LOCK, plan)


def protocol():
    plan = read(LOCK)
    for path, sha in plan["pins"].items():
        verify(path, sha)
    return plan


def quantiles(x):
    return torch.quantile(x, x.new_tensor([.05, .5, .95])).tolist()


@torch.inference_mode()
def build(role, device):
    start = monotonic()
    plan = protocol()
    verify(OLD / WORD, plan["source_file_sha256"])
    verify(ANCHOR / WORD, plan["exact_anchor_sha256"])
    verify(OLD / "mapping.json", plan["source_layout_sha256"])
    state = load_file(OLD / WORD)
    with safe_open(ANCHOR / WORD, framework="pt") as anchor:
        exact = anchor.get_tensor("model.embed_tokens.weight")[plan["selected_ids"]].to(device).float()
    basis = state[BASIS].to(device)
    coeff = state[COEFFICIENTS].to(device)
    original = linear(coeff, basis.T.contiguous()).float()
    wanted = exact.norm(dim=1)
    got = original.norm(dim=1)
    if (got == 0).any() or (wanted == 0).any():
        raise ValueError("The frozen row set contains a zero vector")
    balance = wanted / got
    pooled = wanted.norm() / got.norm()
    factors = balance[:, None] if role == "row" else pooled
    new = (coeff.float() * factors).to(torch.bfloat16).contiguous()
    represented = linear(new, basis.T.contiguous()).float()
    new_norm = represented.norm(dim=1)
    state[COEFFICIENTS] = new.cpu()
    target = WORK / role
    target.mkdir(exist_ok=True, parents=True)
    for source in OLD.iterdir():
        if source.suffix in (".json", ".txt"):
            copyfile(source, target / source.name)
    total = sum(tensor.numel() for tensor in state.values())
    if total != plan["physical_parameters"]:
        raise ValueError("Physical parameter budget changed")
    pending = target / "physical.partial"
    save_file(state, pending, metadata={"format": "pt"})
    pending.replace(target / WORD)
    with safe_open(target / WORD, framework="pt") as stored, safe_open(OLD / WORD, framework="pt") as before:
        if set(stored.keys()) != set(before.keys()):
            raise ValueError("Checkpoint tensor layout changed")
        equal = set(before.keys()) - {COEFFICIENTS}
        if (not torch.equal(stored.get_tensor(COEFFICIENTS), state[COEFFICIENTS])
                or any(not torch.equal(stored.get_tensor(k), before.get_tensor(k)) for k in equal)):
            raise ValueError("An untargeted tensor changed in storage")
    del state
    record = {
        "plan_sha256": digest(LOCK), "physical_parameters": total,
        "model_sha256": digest(target / WORD), "layout_sha256": digest(target / "mapping.json"),
        "exact_tensors": len(equal), "pooled_scale": float(pooled),
        "row_multiplier_q05_median_q95": quantiles(balance),
        "pooled_weight_energy_before": float(got.square().sum() / wanted.square().sum()),
        "pooled_weight_energy_after": float(new_norm.square().sum() / wanted.square().sum()),
        "row_norm_relative_error_before": quantiles((got / wanted - 1).abs()),
        "row_norm_relative_error_after": quantiles((new_norm / wanted - 1).abs()),
        "relative_full_weight_squared_error_before": float((original - exact).square().sum() / exact.square().sum()),
        "relative_full_weight_squared_error_after": float((represented - exact).square().sum() / exact.square().sum()),
        "seconds": monotonic() - start,
    }
    save(ROOT / f"{role}.json", record)
    print(role, "built and otherwise bitwise", record, flush=True)


def model_for(role, device, plan):
    if role == "teacher":
        return load_checkpoint(TEACHER, device)
    if role == "old":
        path, weights, layout = OLD, plan["source_file_sha256"], plan["source_layout_sha256"]
    else:
        path = WORK / role
        proof = read(ROOT / f"{role}.json")
        verify(LOCK, proof["plan_sha256"])
        weights, layout = proof["model_sha256"], proof["layout_sha256"]
    verify(path / WORD, weights)
    verify(path / "mapping.json", layout)
    if digest(path / "tokenizer.json") != digest(OLD / "tokenizer.json"):
        raise ValueError("The original tokenizer changed")
    return load_vocab_tail(path, device)


@torch.inference_mode()
def evaluate(role, device):
    plan = protocol()
    model = model_for(role, device, plan)
    count = sum(p.numel() for p in model.parameters())
    if count != plan["dense_parameters" if role == "teacher" else "physical_parameters"]:
        raise ValueError("Loaded model has unexpected physical parameters")
    tokenizer = Tokenizer.from_file(str(OLD / "tokenizer.json"))
    cohorts = {}
    if role in ARMS:
        for key, item in plan["language"].items():
            seq = sequences(Path(item["dir"]), item["task"], tokenizer, item["context"])
            cohorts[key] = list(batches(seq, BATCH))
    new = plan["fresh"]["records"]
    cohorts["fresh_c4"] = list(batches(
        (s for row in new for s in wiki_windows(row["id"], row["ids"], WINDOW)), BATCH))
    record = {}
    with olmo_layer_rope(model):
        for key, prepared in cohorts.items():
            record[key] = score_task(model, prepared, CHUNK, True)
            print(role, key, len(record[key]), flush=True)
    save(WORK / f"{role}.json", {"plan_sha256": digest(LOCK), "params": count, "rows": record})


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    plan = protocol()
    paths = {role: WORK / f"{role}.json" for role in (*ARMS, *REFERENCES)}
    data = {}
    for role, path in paths.items():
        content = read(path)
        verify(LOCK, content["plan_sha256"])
        data[role] = content["rows"]
        if role in REFERENCES:
            earlier = read(Path(plan["old_records"][role]))["records"]
            data[role].update({c: earlier[c] for c in REUSED})
    summary = []
    for role, reference in [(a, b) for a in ARMS for b in REFERENCES] + [("row", "pooled"), ("old", "teacher")]:
        rng = np.random.default_rng(SEED)
        for cohort in (*REUSED, "fresh_c4"):
            row, _ = result_row(cohort, role, reference, data[role][cohort], data[reference][cohort], rng, plan)
            summary.append(row)
    table(ROOT / "summary.csv", summary)
    flattened = [{"arm": role, "cohort": corpus, **row}
                 for role, by_cohort in data.items() for corpus, rows in by_cohort.items() for row in rows]
    table(ROOT / "paired.csv", flattened)
    decision = {}
    for role in ARMS:
        bound = {r["cohort"]: r["upper"] for r in summary if r["role"] == role and r["reference"] == "teacher"}
        old = next(r for r in summary if r["role"] == role and r["reference"] == "old" and r["cohort"] == "fresh_c4")
        decision[role] = {"teacher_upper": bound, "fresh_vs_old_upper": old["upper"],
                          "strict": max(bound.values()) <= 2 and old["upper"] < 0}
    save(ROOT / "decision.json", {"plan_sha256": digest(LOCK), "raw_sha256": {k: digest(p) for k,p in paths.items()},
                                 "arms": decision})
    print(decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "run", "report"))
    parser.add_argument("--role", choices=(*ARMS, *REFERENCES))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "report":
        report()
    elif args.action == "build" and args.role in ARMS:
        build(args.role, args.device)
    elif args.action == "run" and args.role:
        evaluate(args.role, args.device)
    else:
        parser.error("A valid role is required")
