"""Evaluate an embedding factorization weighted by the frozen first attention block."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_radius import (
    ANCHOR,
    BASIS,
    COEFFICIENTS,
    OLD,
    PRIOR,
    PRIOR_WORK,
    RAW,
    WORD,
    digest,
    read,
    result_row,
    seal,
    table,
    verify,
)
from eval_olmo_vocab_tail_radius import ROOT as RADIUS
from eval_olmo_vocab_tail_sides import BATCH, CHUNK, TEACHER, TEMP, host, old_c4_hosts_and_texts
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail

ROOT = PRIOR.with_name("olmo3_vocab_tail_attention_metric")
WORK = TEMP / ROOT.name
TARGET = WORK / "input"
LOCK = ROOT / "plan.json"
ROLES = ("metric", "old", "teacher")
REUSED = ("pg19", "c4")
SEED, WINDOW, FRESH = 2026121947, 1536, 96


def freeze_fresh(tokenizer):
    hosts, hashes, pins = old_c4_hosts_and_texts()
    earlier = {
        PRIOR: ("fresh", "records"),
        RADIUS: ("fresh", "records"),
        ROOT.with_name("qwen15b_asymmetric_vocabulary"): ("fresh_c4", "records"),
        ROOT.with_name("qwen15b_rank512_fisher"): ("fresh_c4", "records"),
        ROOT.with_name("qwen15b_rank512_target_pca"): ("fresh_c4_shard07", "records"),
        ROOT.with_name("qwen15b_rank512_causal_vocab"): ("documents",),
        ROOT.with_name("qwen15b_rank512_web_exchange"): ("new_web", "blind_records"),
    }
    for folder, keys in earlier.items():
        file = folder / "plan.json"
        source = read(file)
        pins[str(file)] = digest(file)
        for key in keys:
            source = source[key]
        for row in source:
            hosts.add(row["host"])
            hashes.add(row.get("text_sha256") or row.get("source_text_sha256"))
    excluded = len(hosts)
    with gzip.open(RAW, "rt", encoding="utf-8") as stream:
        docs = [(i, json.loads(line)) for i, line in enumerate(stream)]
    docs.sort(
        key=lambda record: hashlib.sha256(f"olmo-weight-attention-metric/{record[0]}".encode()).digest()
    )
    records = []
    for i, doc in docs:
        domain = host(doc)
        signature = hashlib.sha256(doc["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or signature in hashes:
            continue
        ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) < 1024:
            continue
        hosts.add(domain)
        hashes.add(signature)
        records.append(
            {"id": f"olmo-tail-attention-c4-{i:06d}", "host": domain, "text_sha256": signature, "ids": ids}
        )
        if len(records) == FRESH:
            break
    if len(records) != FRESH:
        raise ValueError("Insufficient fresh C4")
    return {"records": records, "excluded_host_count": excluded, "raw_sha256": digest(RAW)}, pins


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    prime = read(PRIOR / "plan.json")
    old = read(PRIOR / "input.json")
    layout = read(OLD / "mapping.json")["logical_rows"]
    selected = prime["selected_ids"]
    count = len(layout) - len(selected)
    if [layout[i] - count for i in selected] != list(range(len(selected))):
        raise ValueError("Changed physical row ordering")
    fresh, pins = freeze_fresh(Tokenizer.from_file(str(OLD / "tokenizer.json")))
    reused = {
        role: str(PRIOR_WORK / f"language_{'teacher' if role == 'teacher' else 'input'}.json")
        for role in ("old", "teacher")
    }
    sources = [
        Path(__file__),
        PRIOR / "input.json",
        PRIOR / "layout_audit.json",
        PRIOR / "teacher_source_audit.json",
        OLD / "tokenizer.json",
        ANCHOR / "config.json",
        Path("src/drydistill/olmo_vocab_tail.py"),
        Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_rope.py"),
        *(Path(path) for path in reused.values()),
        *(Path(s["dir"]) / f"{s['task']}.jsonl" for s in prime["language"].values()),
    ]
    return seal(
        LOCK,
        {
            "source_bf16_sha256": old["weight_sha256"],
            "source_mapping_sha256": old["mapping_sha256"],
            "anchor_bf16_sha256": prime["source_weights_sha256"],
            "selected_ids": selected,
            "rank": prime["rank"],
            "count": old["parameters"],
            "teacher_count": prime["parameters"]["teacher"],
            "fresh": fresh,
            "language": prime["language"],
            "old_records": reused,
            "settings": {"bootstrap": 10000, "seed": SEED, "batch": BATCH, "chunk": CHUNK},
            "metric": {
                "identity": 0.50,
                "retained_weighted_query": 0.125,
                "retained_weighted_key": 0.125,
                "independent_head_value_output": 0.25,
                "layer": 0,
            },
            "construction": "All metric terms have trace hidden size. Q/K use retained physical linear rows and matching "
            "stock RMS gains. OV uses each head's actual V/O composition separately with post-attention "
            "RMS gain, ignoring its input-dependent scalar. Fit rank512 with no input samples/backprop, "
            "preserve every other tensor and archived logical row map.",
            "gate": {"all_teacher_upper_lte": 2, "fresh_same_budget_candidate_upper_lt": 0},
            "pins": pins | {str(p): digest(p) for p in sources},
        },
    )


def lock():
    plan = read(LOCK)
    for path, signature in plan["pins"].items():
        verify(Path(path), signature)
    return plan


def first_block_metrics(state, config, device):
    width = config["hidden_size"]
    heads = config["num_attention_heads"]
    if config["num_key_value_heads"] != heads:
        raise ValueError("This probe assumes the frozen MHA checkpoint")
    layer = "model.layers.0."
    attn = layer + "self_attn."

    def weight(key):
        return state[key].to(device, dtype=torch.float32)

    def gram(key):
        return key.T @ key

    weighted = {}
    for qk, name in (("q", "query"), ("k", "key")):
        tags = config["compact_" + name][0]["keep"]
        norm = weight(attn + qk + "_norm.weight")[tags]
        proj = weight(attn + qk + "_proj.weight")[: len(tags)]
        weighted[qk] = gram(proj * norm[:, None])
    width_per_head = width // heads
    # Separate per-head maps so cross-head cancellation from a singleton is not assumed.
    o = weight(attn + "o_proj.weight") * weight(layer + "post_attention_layernorm.weight")[:, None]
    o = o.reshape(width, heads, width_per_head).transpose(0, 1).contiguous()
    local = o.transpose(1, 2) @ o
    eigen, axes = torch.linalg.eigh(local)
    factor = eigen.clamp_min(0).sqrt()[:, :, None] * axes.transpose(1, 2)
    values = weight(attn + "v_proj.weight").reshape(heads, width_per_head, width)
    weighted["ov"] = gram((factor @ values).reshape(width, width))
    return {k: v * (width / v.diagonal().sum()) for k, v in weighted.items()}


def summarize_metric(x, residual, metrics, cholesky):
    def ratio(y, transform):
        num = (y @ transform).square().sum() if transform is not None else y.square().sum()
        den = (x @ transform).square().sum() if transform is not None else x.square().sum()
        return float(num / den)

    result = {"euclidean": ratio(residual, None), "total_weighted": ratio(residual, cholesky)}
    for role, gram in metrics.items():
        d = ((residual @ gram) * residual).double().sum()
        orig = ((x @ gram) * x).double().sum()
        result[role] = float(d / orig)
    return result


@torch.inference_mode()
def build(device):
    start = monotonic()
    plan = lock()
    verify(OLD / WORD, plan["source_bf16_sha256"])
    verify(ANCHOR / WORD, plan["anchor_bf16_sha256"])
    verify(OLD / "mapping.json", plan["source_mapping_sha256"])
    state = load_file(OLD / WORD)
    metrics = first_block_metrics(state, read(ANCHOR / "config.json"), device)
    weights = plan["metric"]
    width = metrics["q"].shape[0]
    gram = (
        weights["identity"] * torch.eye(width, device=device)
        + weights["retained_weighted_query"] * metrics["q"]
        + weights["retained_weighted_key"] * metrics["k"]
        + weights["independent_head_value_output"] * metrics["ov"]
    )
    gram = (gram + gram.T) * 0.5
    chol = torch.linalg.cholesky(gram)
    with safe_open(ANCHOR / WORD, framework="pt") as exact:
        source = exact.get_tensor("model.embed_tokens.weight")[plan["selected_ids"]].to(device).float()
    old = linear(state[COEFFICIENTS].to(device), state[BASIS].to(device).T).float()
    transformed = source @ chol
    eigen, axes = torch.linalg.eigh(transformed.T @ transformed)
    axes = axes[:, -plan["rank"] :].contiguous()
    coefficients = (transformed @ axes).to(torch.bfloat16)
    basis = torch.linalg.solve_triangular(chol.T, axes, upper=True).T.contiguous().to(torch.bfloat16)
    candidate = linear(coefficients, basis.T).float()
    quality = {
        label: summarize_metric(source, source - approx, metrics, chol)
        for label, approx in (("old", old), ("metric", candidate))
    }
    del source, old, transformed, candidate, metrics, chol, gram, axes
    state[BASIS], state[COEFFICIENTS] = basis.cpu(), coefficients.cpu()
    if sum(t.numel() for t in state.values()) != plan["count"]:
        raise ValueError("Changed the physical parameter budget")
    TARGET.mkdir(parents=True, exist_ok=True)
    for file in OLD.iterdir():
        if file.suffix in (".json", ".txt"):
            copyfile(file, TARGET / file.name)
    tmp = TARGET / "model.partial"
    save_file(state, tmp, metadata={"format": "pt"})
    tmp.replace(TARGET / WORD)
    with safe_open(TARGET / WORD, framework="pt") as after, safe_open(OLD / WORD, framework="pt") as before:
        known = set(before.keys()) - {BASIS, COEFFICIENTS}
        if (
            set(before.keys()) != set(after.keys())
            or any(not torch.equal(before.get_tensor(k), after.get_tensor(k)) for k in known)
            or any(not torch.equal(after.get_tensor(k), state[k]) for k in (BASIS, COEFFICIENTS))
        ):
            raise ValueError("A non-factor tensor changed in physical storage")
    receipt = {
        "plan_sha256": digest(LOCK),
        "model_sha256": digest(TARGET / WORD),
        "parameters": plan["count"],
        "unchanged_tensors": len(known),
        "native_bf16_reconstruction_ratios": quality,
        "weighted_pca_energy": float(eigen[-plan["rank"] :].sum() / eigen.sum()),
        "seconds": monotonic() - start,
        "construction_text_positions": 0,
        "teacher_forward": 0,
        "backward": 0,
    }
    save(ROOT / "metric.json", receipt)
    print("Frozen physical weighted reconstruction", quality, flush=True)


@torch.inference_mode()
def evaluate(role, device):
    plan = lock()
    if role == "teacher":
        model = load_checkpoint(TEACHER, device)
    else:
        path = OLD if role == "old" else TARGET
        sha = plan["source_bf16_sha256"]
        if role == "metric":
            proof = read(ROOT / "metric.json")
            verify(LOCK, proof["plan_sha256"])
            sha = proof["model_sha256"]
        verify(path / WORD, sha)
        verify(path / "mapping.json", plan["source_mapping_sha256"])
        model = load_vocab_tail(path, device)
    count = sum(p.numel() for p in model.parameters())
    if count != plan["teacher_count" if role == "teacher" else "count"]:
        raise ValueError("Native load parameter count changed")
    tokenizer = Tokenizer.from_file(str(OLD / "tokenizer.json"))
    cohorts = {}
    if role == "metric":
        for name, spec in plan["language"].items():
            cohort = sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"])
            cohorts[name] = list(batches(cohort, BATCH))
    cohorts["fresh_c4"] = list(
        batches(
            (span for r in plan["fresh"]["records"] for span in wiki_windows(r["id"], r["ids"], WINDOW)),
            BATCH,
        )
    )
    data = {}
    with olmo_layer_rope(model):
        for name, cohort in cohorts.items():
            data[name] = score_task(model, cohort, CHUNK, True)
            print(role, name, len(data[name]), flush=True)
    save(WORK / f"{role}.json", {"plan_sha256": digest(LOCK), "rows": data})


def report():
    plan = lock()
    raw = {}
    for role in ROLES:
        value = read(WORK / f"{role}.json")
        verify(LOCK, value["plan_sha256"])
        raw[role] = value["rows"]
        if role != "metric":
            reused = read(Path(plan["old_records"][role]))["records"]
            raw[role].update({r: reused[r] for r in REUSED})
    rows = []
    for a, b in (("metric", "old"), ("metric", "teacher"), ("old", "teacher")):
        rng = np.random.default_rng(SEED)
        for cohort in (*REUSED, "fresh_c4"):
            row, _ = result_row(cohort, a, b, raw[a][cohort], raw[b][cohort], rng, plan)
            rows.append(row)
    table(ROOT / "summary.csv", rows)
    table(
        ROOT / "paired.csv",
        [
            {"role": role, "cohort": name, **row}
            for role, data in raw.items()
            for name, values in data.items()
            for row in values
        ],
    )
    stricts = {r["cohort"]: r["upper"] for r in rows if r["role"] == "metric" and r["reference"] == "teacher"}
    paired = next(
        r for r in rows if r["role"] == "metric" and r["reference"] == "old" and r["cohort"] == "fresh_c4"
    )
    out = {
        "plan_sha256": digest(LOCK),
        "raw_sha256": {role: digest(WORK / f"{role}.json") for role in ROLES},
        "teacher_upper": stricts,
        "fresh_vs_old_upper": paired["upper"],
        "strict_pass": max(stricts.values()) <= 2 and paired["upper"] < 0,
    }
    save(ROOT / "decision.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "build", "run", "report"))
    p.add_argument("--role", choices=ROLES)
    p.add_argument("--device", default="cuda:4")
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "build":
        build(args.device)
    elif args.action == "report":
        report()
    elif args.role:
        evaluate(args.role, args.device)
    else:
        p.error("Run requires a role")
