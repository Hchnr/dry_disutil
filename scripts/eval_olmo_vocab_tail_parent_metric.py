"""Fit a first-layer response subspace to the fixed exact-parent vocabulary residuals."""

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
from eval_olmo_vocab_tail_attention_metric import first_block_metrics, summarize_metric
from eval_olmo_vocab_tail_parent import ATTENTION, BATCH, CHUNK, DOCS, EXTRA, TEACHER, WINDOW
from eval_olmo_vocab_tail_parent import ROOT as PARENT
from eval_olmo_vocab_tail_parent import TARGET as SOURCE
from eval_olmo_vocab_tail_parent import WORK as PARENT_WORK
from eval_olmo_vocab_tail_radius import (
    ANCHOR,
    BASIS,
    COEFFICIENTS,
    RAW,
    WORD,
    digest,
    read,
    result_row,
    seal,
    table,
    verify,
)
from eval_olmo_vocab_tail_sides import host, old_c4_hosts_and_texts
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_parent import load_parent_vocab

ROOT = PARENT.with_name("olmo3_vocab_tail_parent_metric")
WORK = PARENT_WORK.with_name(ROOT.name)
TARGET = WORK / "input"
LOCK, RECEIPT = ROOT / "plan.json", ROOT / "construction.json"
SEED = 2026121959
ROLES = ("teacher", "parent", "weighted")
FROZEN = ("pg19", "c4", "fresh_c4")
NEW = "unseen_c4"


def distinct_c4(tokenizer, pins):
    blocked_hosts, blocked_text, source_pins = old_c4_hosts_and_texts()
    exclusions = {
        PARENT: ("fresh", "records"),
        ATTENTION: ("fresh", "records"),
        PARENT.with_name("olmo3_vocab_tail_radius"): ("fresh", "records"),
        PARENT.with_name("qwen15b_late_ffn_exchange"): ("fresh_c4", "records"),
        PARENT.with_name("qwen15b_retied_output_tail"): ("fresh_c4", "records"),
        PARENT.with_name("qwen15b_asymmetric_vocabulary"): ("fresh_c4", "records"),
        PARENT.with_name("qwen15b_rank512_target_pca"): ("fresh_c4_shard07", "records"),
        PARENT.with_name("qwen15b_rank512_fisher"): ("fresh_c4", "records"),
        PARENT.with_name("qwen15b_rank512_causal_vocab"): ("documents",),
        PARENT.with_name("qwen15b_rank512_web_exchange"): ("new_web", "blind_records"),
    }
    for directory, keys in exclusions.items():
        path = directory / "plan.json"
        rows = read(path)
        pins[str(path)] = digest(path)
        for key in keys:
            rows = rows[key]
        for row in rows:
            blocked_hosts.add(row["host"])
            blocked_text.add(row.get("text_sha256") or row.get("source_text_sha256"))
    pins.update(source_pins)
    excluded = len(blocked_hosts)
    with gzip.open(RAW, "rt", encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"olmo-parent-metric-c4-v1/{i}".encode()).digest())
    selected = []
    for i in order:
        row = rows[i]
        domain = host(row)
        checksum = hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not domain or domain in blocked_hosts or checksum in blocked_text:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) < 1024:
            continue
        selected.append({
            "id": f"olmo-parent-metric-c4-validation07-{i:06d}", "host": domain,
            "text_sha256": checksum, "ids": ids,
        })
        blocked_hosts.add(domain)
        blocked_text.add(checksum)
        if len(selected) == DOCS:
            break
    if len(selected) != DOCS:
        raise ValueError("Expected the preregistered number of independent C4 hosts")
    return {"records": selected, "excluded_hosts": excluded}


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    proof = read(PARENT / "parent.json")
    verify(PARENT / "plan.json", proof["plan_sha256"])
    plan = read(PARENT / "plan.json")
    previous = read(PARENT / "decision.json")
    metric = read(ATTENTION / "plan.json")["metric"]
    dense_protocol = PARENT.with_name("olmo3_vocab_tail_fused_decode") / "protocol.json"
    teacher = read(dense_protocol)["teacher"]
    if Path(teacher["path"]).resolve() != TEACHER.resolve():
        raise ValueError("The archived physical teacher path changed")
    sources = (
        Path(__file__), PARENT / "parent.json", PARENT / "decision.json", ATTENTION / "plan.json", dense_protocol,
        Path("scripts/eval_olmo_vocab_tail_attention_metric.py"), Path("src/drydistill/olmo_vocab_parent.py"),
        Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/eval_score.py"), RAW,
        SOURCE / "tokenizer.json",
    )
    pins = {str(p): digest(p) for p in sources}
    new = distinct_c4(Tokenizer.from_file(str(SOURCE / "tokenizer.json")), pins)
    return seal(LOCK, {
        "pins": pins, "fresh": new, "selected_ids": plan["selected_ids"], "language": plan["language"],
        "rank": plan["rank"], "settings": {"bootstrap": 10000, "seed": SEED},
        "metric": metric, "count": proof["parameters"], "teacher_count": plan["teacher_count"],
        "teacher_files": teacher["sha256"],
        "anchor": plan["anchor_sha256"],
        "parent": {WORD: proof["main_sha256"], EXTRA: proof["aux_sha256"], "mapping.json": proof["mapping_sha256"]},
        "past_scores": previous["raw_sha256"] | {"first_teacher": digest(Path(plan["old_scores"]["teacher"]))},
        "original_teacher_archive": plan["old_scores"]["teacher"],
        "method": "Keep every exact parent index, BF16 mixing scalar and logical row fixed. Fit one rank-511 strict "
                  "physical subspace to the matrix of original embeddings minus their fixed parent predictions, after "
                  "multiplying by the Cholesky factor of the archived first-block response metric. No text input.",
        "gate": {"all_teacher_upper_le": 2, "new_vs_parent_upper_lt": 0},
    })


def locked():
    plan = read(LOCK)
    for name, expected in plan["pins"].items():
        verify(Path(name), expected)
    return plan


@torch.inference_mode()
def build(device):
    plan = locked()
    for name, checksum in plan["parent"].items():
        verify(SOURCE / name, checksum)
    verify(ANCHOR / WORD, plan["anchor"])
    tick = monotonic()
    state = load_file(SOURCE / WORD)
    parts = load_file(SOURCE / EXTRA, device=str(device))
    weights = plan["metric"]
    metrics = first_block_metrics(state, read(ANCHOR / "config.json"), device)
    width = metrics["q"].shape[0]
    gram = (
        weights["identity"] * torch.eye(width, device=device)
        + weights["retained_weighted_query"] * metrics["q"]
        + weights["retained_weighted_key"] * metrics["k"]
        + weights["independent_head_value_output"] * metrics["ov"]
    )
    chol = torch.linalg.cholesky((gram + gram.T) * 0.5)
    with safe_open(ANCHOR / WORD, framework="pt") as checkpoint:
        exact = checkpoint.get_tensor("model.embed_tokens.weight")[plan["selected_ids"]].to(device).float()
    dense = state["model.embed_tokens.weight"]
    addend = dense.to(device)[parts["parents"]].float() * parts["gain"][:, None].float()
    target = (exact - addend) @ chol
    eigenvalues, axes = torch.linalg.eigh(target.T @ target)
    axes = axes[:, -plan["rank"]:].contiguous()
    factors = (target @ axes).to(torch.bfloat16)
    basis = torch.linalg.solve_triangular(chol.T, axes, upper=True).T.contiguous().to(torch.bfloat16)
    old = linear(state[COEFFICIENTS].to(device), state[BASIS].to(device).T)
    new = linear(factors, basis.T)
    errors = {
        role: summarize_metric(exact, exact - (residual.float() + addend).to(torch.bfloat16).float(), metrics, chol)
        for role, residual in (("parent", old), ("weighted", new))
    }
    state[COEFFICIENTS], state[BASIS] = factors.cpu(), basis.cpu()
    if sum(v.numel() for v in state.values()) + parts["gain"].numel() != plan["count"]:
        raise ValueError("Parameterized the archived student at a different physical budget")
    TARGET.mkdir(parents=True, exist_ok=True)
    for file in SOURCE.iterdir():
        if file.name != WORD and file.suffix in (".json", ".txt", ".safetensors"):
            copyfile(file, TARGET / file.name)
    temporary = TARGET / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(TARGET / WORD)
    pair = (TARGET / WORD, SOURCE / WORD)
    with safe_open(pair[0], framework="pt") as saved, safe_open(pair[1], framework="pt") as parent:
        identical = set(parent.keys()) - {BASIS, COEFFICIENTS}
        if set(saved.keys()) != set(parent.keys()) or not all(
            torch.equal(saved.get_tensor(k), parent.get_tensor(k)) for k in identical
        ):
            raise ValueError("A non-factor tensor changed")
    for name in (EXTRA, "mapping.json"):
        verify(TARGET / name, plan["parent"][name])
    data = {
        "plan_sha256": digest(LOCK), "checkpoint_sha256": digest(TARGET / WORD), "params": plan["count"],
        "fixed_tensors": len(identical), "anchor_bytes_identical": True, "embedding_error": errors,
        "residual_weighted_energy_fraction": float(eigenvalues[-plan["rank"]:].sum() / eigenvalues.sum()),
        "construction_tokens": 0, "teacher_forwards": 0, "backward_passes": 0, "seconds": monotonic() - tick,
    }
    save(RECEIPT, data)
    print(data, flush=True)


@torch.inference_mode()
def evaluate(role, device):
    plan = locked()
    if role == "teacher":
        for name, checksum in plan["teacher_files"].items():
            verify(TEACHER / name, checksum)
        model = load_checkpoint(TEACHER, device)
    else:
        checkpoint = SOURCE if role == "parent" else TARGET
        mark = plan["parent"][WORD]
        if role == "weighted":
            receipt = read(RECEIPT)
            verify(LOCK, receipt["plan_sha256"])
            mark = receipt["checkpoint_sha256"]
        verify(checkpoint / WORD, mark)
        for name in (EXTRA, "mapping.json"):
            verify(checkpoint / name, plan["parent"][name])
        model = load_parent_vocab(checkpoint, device)
    expected = plan["count"] if role != "teacher" else plan["teacher_count"]
    if sum(x.numel() for x in model.parameters()) != expected:
        raise ValueError("Unexpected physical parameter count")
    corpus = {NEW: [
        window
        for record in plan["fresh"]["records"]
        for window in wiki_windows(record["id"], record["ids"], WINDOW)
    ]}
    if role == "weighted":
        tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
        for name, spec in plan["language"].items():
            corpus[name] = list(sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"]))
        corpus["fresh_c4"] = [
            window
            for record in read(PARENT / "plan.json")["fresh"]["records"]
            for window in wiki_windows(record["id"], record["ids"], WINDOW)
        ]
    result = {}
    with olmo_layer_rope(model):
        for name, docs in corpus.items():
            result[name] = score_task(model, list(batches(docs, BATCH)), CHUNK, True)
            print(role, name, len(result[name]), flush=True)
    save(WORK / f"{role}.json", {"plan_sha256": digest(LOCK), "rows": result})


def report():
    plan = locked()
    all_roles = {}
    for role in ROLES:
        run = read(WORK / f"{role}.json")
        verify(LOCK, run["plan_sha256"])
        all_roles[role] = run["rows"]
        if role in ("teacher", "parent"):
            path = PARENT_WORK / f"{role}.json"
            verify(path, plan["past_scores"][role])
            all_roles[role].update(read(path)["rows"])
    old_teacher = Path(plan["original_teacher_archive"])
    verify(old_teacher, plan["past_scores"]["first_teacher"])
    all_roles["teacher"].update({k: v for k, v in read(old_teacher)["records"].items() if k in FROZEN})
    summary = []
    for a, b in (("weighted", "teacher"), ("weighted", "parent"), ("parent", "teacher")):
        rng = np.random.default_rng(SEED)
        for name in (*FROZEN, NEW):
            row, _ = result_row(name, a, b, all_roles[a][name], all_roles[b][name], rng, plan)
            summary.append(row)
    table(ROOT / "summary.csv", summary)
    table(ROOT / "per_document.csv", [
        {"role": role, "cohort": name, **row}
        for role, groups in all_roles.items() for name, docs in groups.items() for row in docs
    ])
    bound = {row["cohort"]: row["upper"] for row in summary if row["role"] == "weighted" and row["reference"] == "teacher"}
    best = next(
        row["upper"] for row in summary if row["cohort"] == NEW
        and row["role"] == "weighted" and row["reference"] == "parent"
    )
    decision = {
        "plan_sha256": digest(LOCK), "teacher_upper": bound, "new_vs_parent_upper": best,
        "strict_pass": max(bound.values()) <= 2 and best < 0,
    }
    save(ROOT / "decision.json", decision)
    print(decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "evaluate", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "build":
        build(torch.device(args.device))
    elif args.action == "report":
        report()
    elif args.role:
        evaluate(args.role, torch.device(args.device))
    else:
        parser.error("Evaluation requires a role")
