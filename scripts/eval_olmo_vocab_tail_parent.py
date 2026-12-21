"""Evaluate weight-only exact-row prediction of compact OLMo embeddings."""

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
from eval_olmo_vocab_tail_attention_metric import ROOT as ATTENTION
from eval_olmo_vocab_tail_attention_metric import TARGET as METRIC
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
from drydistill.olmo_vocab_parent import load_parent_vocab
from drydistill.olmo_vocab_tail import load_vocab_tail

ROOT = PRIOR.with_name("olmo3_vocab_tail_parent")
WORK = TEMP / ROOT.name
TARGET = WORK / "input"
LOCK = ROOT / "plan.json"
EXTRA = "embedding_parent.safetensors"
ROLES = ("parent", "old", "metric", "teacher")
REUSED = ("pg19", "c4")
SEED, WINDOW, DOCS = 2026121951, 1536, 96


def fresh(tokenizer):
    hosts, texts, pins = old_c4_hosts_and_texts()
    exclusions = {p: ("fresh", "records") for p in (PRIOR, RADIUS, ATTENTION)}
    exclusions.update(
        {
            ROOT.with_name("qwen15b_asymmetric_vocabulary"): ("fresh_c4", "records"),
            ROOT.with_name("qwen15b_retied_output_tail"): ("fresh_c4", "records"),
            ROOT.with_name("qwen15b_rank512_fisher"): ("fresh_c4", "records"),
            ROOT.with_name("qwen15b_rank512_target_pca"): ("fresh_c4_shard07", "records"),
            ROOT.with_name("qwen15b_rank512_causal_vocab"): ("documents",),
            ROOT.with_name("qwen15b_rank512_web_exchange"): ("new_web", "blind_records"),
        }
    )
    for path, keys in exclusions.items():
        file = path / "plan.json"
        data = read(file)
        pins[str(file)] = digest(file)
        for key in keys:
            data = data[key]
        for row in data:
            hosts.add(row["host"])
            texts.add(row.get("text_sha256") or row.get("source_text_sha256"))
    blocked = len(hosts)
    with gzip.open(RAW, "rt", encoding="utf8") as stream:
        rows = [(i, json.loads(line)) for i, line in enumerate(stream)]
    rows.sort(key=lambda x: hashlib.sha256(f"olmo-parent-tail-v1/{x[0]}".encode()).digest())
    selected = []
    for index, row in rows:
        domain = host(row)
        short = hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or short in texts:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) < 1024:
            continue
        selected.append(
            {
                "id": f"olmo-parent-c4-validation07-{index:06d}",
                "host": domain,
                "text_sha256": short,
                "ids": ids,
            }
        )
        hosts.add(domain)
        texts.add(short)
        if len(selected) == DOCS:
            break
    if len(selected) != DOCS:
        raise ValueError("Insufficient C4 holdout coverage")
    return {"records": selected, "excluded_hosts": blocked, "raw_sha256": digest(RAW)}, pins


def freeze():
    ROOT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    base = read(PRIOR / "plan.json")
    old = read(PRIOR / "input.json")
    metric = read(ATTENTION / "metric.json")
    selected = base["selected_ids"]
    layout = read(OLD / "mapping.json")["logical_rows"]
    exact = len(layout) - len(selected)
    if [layout[i] - exact for i in selected] != list(range(len(selected))):
        raise ValueError("The old IDs are not in sorted tail order")
    slices = fresh(Tokenizer.from_file(str(OLD / "tokenizer.json")))
    reuse = {
        "teacher": str(PRIOR_WORK / "language_teacher.json"),
        "old": str(PRIOR_WORK / "language_input.json"),
        "metric": str(METRIC.parent / "metric.json"),
    }
    files = [
        Path(__file__),
        Path("src/drydistill/olmo_vocab_parent.py"),
        Path("src/drydistill/olmo_vocab_tail.py"),
        Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_rope.py"),
        PRIOR / "input.json",
        PRIOR / "teacher_source_audit.json",
        ATTENTION / "metric.json",
        OLD / "tokenizer.json",
        Path("scripts/eval_olmo_vocab_tail_sides.py"),
        *map(Path, reuse.values()),
        *(Path(v["dir"]) / f"{v['task']}.jsonl" for v in base["language"].values()),
    ]
    width = int(read(OLD / "config.json")["hidden_size"])
    return seal(
        LOCK,
        {
            "source_sha256": old["weight_sha256"],
            "source_mapping_sha256": old["mapping_sha256"],
            "metric_sha256": metric["model_sha256"],
            "anchor_sha256": base["source_weights_sha256"],
            "teacher_count": base["parameters"]["teacher"],
            "old_count": old["parameters"],
            "count": old["parameters"] - width,
            "logical_parent_count": len(selected),
            "selected_ids": selected,
            "rank": base["rank"] - 1,
            "dropped_direction": "first of the ascending ordered tail basis",
            "language": base["language"],
            "fresh": slices[0],
            "old_scores": reuse,
            "settings": {
                "bootstrap": 10000,
                "seed": SEED,
                "retrieval_topk": 8,
                "retrieval_chunk": 256,
                "gain_grid": 16,
            },
            "objective": "Keep 511 archived tail directions and one BF16 scalar per tail row. Find up to eight existing exact "
            "rows by BF16 residual-space inner product divided by the candidate parent residual norm. Choose "
            "the highest exact float32 reduction with gain round(clamp(OLS,0,1)*16)/16 and tie-broken parent id. "
            "Regress the remainder into the retained shared basis. No corpus is used to build the weights.",
            "advance": {"all_teacher_upper_le": 2, "fresh_vs_original_upper_lt": 0},
            "pins": slices[1] | {str(p): digest(p) for p in files},
        },
    )


def protocol():
    value = read(LOCK)
    for path, mark in value["pins"].items():
        verify(Path(path), mark)
    return value


def choose(exact, dense, basis, settings):
    orth = torch.linalg.qr(basis.float().T, mode="reduced").Q
    tails = exact - (exact @ orth) @ orth.T
    prototypes = dense - (dense @ orth) @ orth.T
    denom = prototypes.norm(dim=1)
    good = denom > 0
    normalized = prototypes / denom.clamp_min(1.0e-12)[:, None]
    packed = normalized.to(torch.bfloat16)
    parents, gains = [], []
    for t in tails.split(settings["retrieval_chunk"]):
        screening = (t.to(torch.bfloat16) @ packed.T).float()
        screening.masked_fill_(~good[None], -torch.inf)
        shortlist = screening.topk(settings["retrieval_topk"], dim=1).indices.sort(dim=1).values
        vec = prototypes[shortlist]
        energy = denom[shortlist].square()
        dot = (vec * t[:, None, :]).sum(dim=-1)
        steps = settings["gain_grid"]
        gamma = ((dot / energy.clamp_min(1.0e-12)).clamp(0, 1) * steps).round() / steps
        value = gamma * (2 * dot - gamma * energy)
        pos = value.argmax(dim=1, keepdim=True)
        parents.append(shortlist.gather(1, pos).squeeze(1))
        gains.append(gamma.gather(1, pos).squeeze(1))
    return torch.cat(parents), torch.cat(gains)


@torch.inference_mode()
def build(device):
    started = monotonic()
    plan = protocol()
    for path, mark in (
        (OLD / WORD, plan["source_sha256"]),
        (ANCHOR / WORD, plan["anchor_sha256"]),
        (OLD / "mapping.json", plan["source_mapping_sha256"]),
    ):
        verify(path, mark)
    with safe_open(ANCHOR / WORD, framework="pt") as source:
        exact = source.get_tensor("model.embed_tokens.weight")[plan["selected_ids"]].to(device).float()
    state = load_file(OLD / WORD)
    old_basis = state[BASIS].to(device)
    if old_basis.shape[0] != plan["rank"] + 1:
        raise ValueError("Expected the full old rank")
    dense = state["model.embed_tokens.weight"].to(device).float()
    basis = old_basis[1:].contiguous()
    ids, gains = choose(exact, dense, basis, plan["settings"])
    stable_basis = basis.float()
    gram = torch.linalg.cholesky(stable_basis @ stable_basis.T)
    target = exact - gains[:, None] * dense[ids]
    coefficients = (
        torch.cholesky_solve((target @ stable_basis.T).T.contiguous(), gram).T.contiguous().to(torch.bfloat16)
    )
    gains = gains.to(torch.bfloat16)
    new = (
        (linear(coefficients, basis.T).float() + gains[:, None].float() * dense[ids])
        .to(torch.bfloat16)
        .float()
    )
    old = linear(state[COEFFICIENTS].to(device), old_basis.T).float()
    before = (old - exact).square().sum().double() / exact.square().sum().double()
    after = (new - exact).square().sum().double() / exact.square().sum().double()
    state[BASIS], state[COEFFICIENTS] = basis.cpu(), coefficients.cpu()
    extras = {"parents": ids.to(dtype=torch.int32, device="cpu"), "gain": gains.cpu()}
    fixed = sum(v.numel() for v in state.values())
    if fixed + extras["gain"].numel() != plan["count"]:
        raise ValueError("The physical parameter count changed")
    TARGET.mkdir(exist_ok=True, parents=True)
    for file in OLD.iterdir():
        if file.suffix in (".json", ".txt") and file.name != "mapping.json":
            copyfile(file, TARGET / file.name)
    mapping = {**read(OLD / "mapping.json"), "parameters": fixed, "effective_parameters": plan["count"]}
    save(TARGET / "mapping.json", mapping)
    for path, contents in ((WORD, state), (EXTRA, extras)):
        tmp = TARGET / (path + ".partial")
        save_file(contents, tmp, metadata={"format": "pt"})
        tmp.replace(TARGET / path)
    with safe_open(TARGET / WORD, framework="pt") as actual, safe_open(OLD / WORD, framework="pt") as prior:
        names = set(prior.keys()) - {COEFFICIENTS, BASIS}
        if (
            set(actual.keys()) != set(prior.keys())
            or any(not torch.equal(actual.get_tensor(n), prior.get_tensor(n)) for n in names)
            or any(not torch.equal(actual.get_tensor(n), state[n]) for n in (BASIS, COEFFICIENTS))
        ):
            raise ValueError("Unexpected part of the physical artifact changed")
    with safe_open(TARGET / EXTRA, framework="pt") as stored:
        if any(not torch.equal(stored.get_tensor(n), arr) for n, arr in extras.items()):
            raise ValueError("Changed parent map on disk")
    record = {
        "plan_sha256": digest(LOCK),
        "parameters": plan["count"],
        "non_target_tensors": len(names),
        "main_sha256": digest(TARGET / WORD),
        "aux_sha256": digest(TARGET / EXTRA),
        "mapping_sha256": digest(TARGET / "mapping.json"),
        "parent_index_buffer_bytes": extras["parents"].numel() * extras["parents"].element_size(),
        "relative_squared_weight_error_before": float(before),
        "relative_squared_weight_error_after": float(after),
        "nonzero_parents": int((gains > 0).sum()),
        "different_parent_ids": int(ids.unique().numel()),
        "gain_quantiles": torch.quantile(gains.float(), xquant(gains)).tolist(),
        "seconds": monotonic() - started,
        "training_tokens": 0,
        "teacher_forward": 0,
        "backward": 0,
    }
    save(ROOT / "parent.json", record)
    print(record, flush=True)


def xquant(gains):
    return torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=gains.device)


@torch.inference_mode()
def evaluate(role, device):
    plan = protocol()
    if role == "teacher":
        model = load_checkpoint(TEACHER, device)
        count = plan["teacher_count"]
    elif role == "parent":
        proof = read(ROOT / "parent.json")
        verify(LOCK, proof["plan_sha256"])
        for key, path in (("main_sha256", WORD), ("aux_sha256", EXTRA), ("mapping_sha256", "mapping.json")):
            verify(TARGET / path, proof[key])
        model = load_parent_vocab(TARGET, device)
        count = plan["count"]
    else:
        path, expected = (OLD, plan["source_sha256"]) if role == "old" else (METRIC, plan["metric_sha256"])
        verify(path / WORD, expected)
        model = load_vocab_tail(path, device)
        count = plan["old_count"]
    if sum(p.numel() for p in model.parameters()) != count:
        raise ValueError("The physical count differs after the native load")
    tokenizer = Tokenizer.from_file(str(OLD / "tokenizer.json"))
    ready = {}
    if role == "parent":
        for name, spec in plan["language"].items():
            ready[name] = list(
                batches(sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"]), BATCH)
            )
    ready["fresh_c4"] = list(
        batches(
            (
                window
                for record in plan["fresh"]["records"]
                for window in wiki_windows(record["id"], record["ids"], WINDOW)
            ),
            BATCH,
        )
    )
    rows = {}
    with olmo_layer_rope(model):
        for name, batch in ready.items():
            rows[name] = score_task(model, batch, CHUNK, True)
            print(role, name, len(rows[name]), flush=True)
    save(WORK / f"{role}.json", {"plan_sha256": digest(LOCK), "parameters": count, "rows": rows})


def report():
    plan = protocol()
    raw = {}
    for role in ROLES:
        value = read(WORK / f"{role}.json")
        verify(LOCK, value["plan_sha256"])
        rows = value["rows"]
        if role != "parent":
            reused = read(Path(plan["old_scores"][role]))
            baseline = reused.get("records", reused.get("rows"))
            rows.update({cohort: baseline[cohort] for cohort in REUSED})
        raw[role] = rows
    summary = []
    for a, b in (
        ("parent", "teacher"),
        ("parent", "old"),
        ("parent", "metric"),
        ("old", "teacher"),
        ("metric", "teacher"),
    ):
        rng = np.random.default_rng(SEED)
        for cohort in (*REUSED, "fresh_c4"):
            result, _ = result_row(cohort, a, b, raw[a][cohort], raw[b][cohort], rng, plan)
            summary.append(result)
    table(ROOT / "summary.csv", summary)
    table(
        ROOT / "paired.csv",
        [
            {"role": role, "cohort": name, **row}
            for role, d in raw.items()
            for name, rows in d.items()
            for row in rows
        ],
    )
    upper = {
        r["cohort"]: r["upper"] for r in summary if r["role"] == "parent" and r["reference"] == "teacher"
    }
    gain = next(
        r["upper"]
        for r in summary
        if r["role"] == "parent" and r["reference"] == "old" and r["cohort"] == "fresh_c4"
    )
    decision = {
        "plan_sha256": digest(LOCK),
        "raw_sha256": {r: digest(WORK / f"{r}.json") for r in ROLES},
        "teacher_upper": upper,
        "fresh_vs_original_upper": gain,
        "strict_pass": max(upper.values()) <= 2 and gain < 0,
    }
    save(ROOT / "decision.json", decision)
    print(decision, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("action", choices=("freeze", "build", "run", "report"))
    args.add_argument("--role", choices=ROLES)
    args.add_argument("--device", default="cuda:4")
    selected = args.parse_args()
    if selected.action == "freeze":
        freeze()
    elif selected.action == "build":
        build(selected.device)
    elif selected.action == "report":
        report()
    elif selected.role:
        evaluate(selected.role, selected.device)
    else:
        args.error("Run requires a role")
