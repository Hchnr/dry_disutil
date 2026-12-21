"""Refit both stored reference gains and the shared input basis without text."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from compression_nll import load_checkpoint
from eval_olmo_vocab_paired_parent import (
    ANCHOR,
    BASIS,
    BATCH,
    CHUNK,
    COEFFICIENTS,
    EMBED,
    EXTRA,
    METRIC_LOCK,
    PAST,
    PRIOR,
    PRIOR_FRESH,
    PRIOR_LOCK,
    TEACHER,
    WINDOW,
    WORD,
    digest,
    first_block_metrics,
    read,
    result_row,
    seal,
    table,
    verify,
)
from eval_olmo_vocab_paired_parent import FRESH as PREVIOUS_FRESH
from eval_olmo_vocab_paired_parent import LOCK as PREVIOUS_LOCK
from eval_olmo_vocab_paired_parent import OUT as SOURCE
from eval_olmo_vocab_paired_parent import RECEIPT as PREVIOUS_RECEIPT
from eval_olmo_vocab_paired_parent import ROOT as PREVIOUS
from eval_olmo_vocab_paired_parent import WORK as PREVIOUS_WORK
from eval_olmo_vocab_tail_late_ffn import DOCS, RAW, host, old_c4_hosts_and_texts
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import SECOND_PARENT, load_paired_parent_vocab

ROOT = PREVIOUS.with_name("olmo3_vocab_joint_refit")
WORK = PREVIOUS_WORK.with_name(ROOT.name)
OUT = WORK / "joint_refit"
LOCK = ROOT / "plan.json"
RECEIPT = ROOT / "construction.json"
FRESH = "joint_refit_c4"
COHORTS = (*PAST, PREVIOUS_FRESH, FRESH)
ROLES = ("teacher", "paired_rank384", "joint_refit")
SEED = 2026121982


def frozen_c4(tokenizer):
    hosts, texts, pins = old_c4_hosts_and_texts()

    def inspect(block):
        if isinstance(block, list):
            for row in block:
                if isinstance(row, (dict, list)):
                    inspect(row)
        if isinstance(block, dict):
            if block.get("host"):
                hosts.add(block["host"])
                mark = block.get("text_sha256") or block.get("source_text_sha256")
                if mark:
                    texts.add(mark)
            else:
                for value in block.values():
                    if isinstance(value, (dict, list)):
                        inspect(value)

    for path in sorted(ROOT.parent.glob("*/plan.json")):
        size = (len(hosts), len(texts))
        inspect(read(path))
        if size != (len(hosts), len(texts)):
            pins[str(path)] = digest(path)
    excluded = len(hosts)
    with gzip.open(RAW, "rt", encoding="utf8") as stream:
        documents = [json.loads(line) for line in stream]
    order = sorted(range(len(documents)), key=lambda i: hashlib.sha256(f"olmo3-vocab-joint-refit/{i}".encode()).digest())
    result = []
    for index in order:
        row = documents[index]
        domain = host(row)
        mark = hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or mark in texts:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) >= 1024:
            result.append({"id": f"olmo-vocab-joint-refit-{index:06d}", "host": domain, "text_sha256": mark, "ids": ids})
            hosts.add(domain)
            texts.add(mark)
            if len(result) == DOCS:
                return {"records": result, "excluded_hosts": excluded}, pins | {str(RAW): digest(RAW)}
    raise ValueError("Insufficient held-out C4 hosts")


def freeze():
    if LOCK.is_file():
        return locked()
    previous, weights = read(PREVIOUS_LOCK), read(PREVIOUS_RECEIPT)
    verify(PREVIOUS_LOCK, weights["plan_sha256"])
    c4, historical = frozen_c4(Tokenizer.from_file(str(SOURCE / "tokenizer.json")))
    inputs = (
        Path(__file__), PREVIOUS_LOCK, PREVIOUS_RECEIPT, PREVIOUS / "per_document.csv",
        PRIOR_LOCK, METRIC_LOCK, PRIOR.with_name("olmo3_vocab_tail_parent") / "plan.json",
        SOURCE / "tokenizer.json", Path("src/drydistill/olmo_vocab_paired_parent.py"),
        Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py"),
        Path("scripts/eval_olmo_vocab_paired_parent.py"), Path("scripts/eval_olmo_vocab_tail_late_ffn.py"),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {
        "inputs": historical | {str(path): digest(path) for path in inputs}, "fresh_c4": c4,
        "source": weights["sha256"], "dense_embedding_sha256": previous["dense_anchor_sha256"],
        "teacher_files": previous["teacher_files"], "teacher_parameters": previous["physical"]["teacher"],
        "parameters": weights["parameters"], "selected_ids": previous["selected_ids"],
        "rank": previous["rank"], "metric": previous["metric"], "coefficient_updates": 2,
        "settings": {"bootstrap": 10000, "seed": SEED}, "gate": {"teacher_upper": 2.0, "fresh_parent_upper": 0.1},
        "rule": "Freeze both reference row IDs. Refit the shared metric PCA on the combined residual, then solve "
                "each two-coordinate gain problem after projecting out that shared basis. Repeat the gain step twice "
                "and close with a basis refit. Use realized BF16 gains and refit shared coefficients against the stored "
                "BF16 basis. Use no construction text or teacher forwards. Only the basis, coefficients and both "
                "gain tables may change. Evaluate on six prior cohorts and one new host-disjoint C4 cohort.",
    })


def locked():
    plan = read(LOCK)
    for path, mark in plan["inputs"].items():
        verify(Path(path), mark)
    return plan


def project_out(values, axes):
    return values - (values @ axes) @ axes.T


def fit_gains(x, a, b, old):
    aa, bb = a.square().sum(1).clamp_min(1e-12), b.square().sum(1).clamp_min(1e-12)
    ab, ax, bx = (a * b).sum(1), (a * x).sum(1), (b * x).sum(1)
    determinant = (aa * bb - ab.square()).clamp_min(1e-12)
    interior = ((bb * ax - ab * bx) / determinant, (aa * bx - ab * ax) / determinant)
    zero, one = torch.zeros_like(aa), torch.ones_like(aa)
    candidates = torch.stack([
        old, torch.stack(interior, dim=1).clamp(0, 1),
        torch.stack((zero, (bx / bb).clamp(0, 1)), dim=1),
        torch.stack((one, ((bx - ab) / bb).clamp(0, 1)), dim=1),
        torch.stack(((ax / aa).clamp(0, 1), zero), dim=1),
        torch.stack((((ax - ab) / aa).clamp(0, 1), one), dim=1),
    ], dim=1).to(torch.bfloat16).float()
    u, v = candidates.unbind(dim=2)
    loss = u.square() * aa[:, None] + v.square() * bb[:, None] + 2 * (u * v * ab[:, None] - u * ax[:, None] - v * bx[:, None])
    return candidates[torch.arange(len(x), device=x.device), loss.argmin(dim=1)]


@torch.inference_mode()
def build(device):
    plan = locked()
    for name, mark in plan["source"].items():
        verify(SOURCE / name, mark)
    verify(ANCHOR / WORD, plan["dense_embedding_sha256"])
    state = load_file(SOURCE / WORD)
    weights = plan["metric"]
    metrics = first_block_metrics(state, read(ANCHOR / "config.json"), device)
    gram = (
        weights["identity"] * torch.eye(state[BASIS].shape[1], device=device)
        + weights["retained_weighted_query"] * metrics["q"]
        + weights["retained_weighted_key"] * metrics["k"]
        + weights["independent_head_value_output"] * metrics["ov"]
    )
    chol = torch.linalg.cholesky((gram + gram.T) * 0.5)
    del metrics, gram
    with safe_open(ANCHOR / WORD, framework="pt") as dense:
        x = dense.get_tensor(EMBED)[plan["selected_ids"]].to(device).float()
    refs = [load_file(SOURCE / name) for name in (EXTRA, SECOND_PARENT)]
    a, b = [state[EMBED][r["parents"].long()].to(device).float() for r in refs]
    original_gains = torch.stack([r["gain"].to(device).float() for r in refs], dim=1)
    xw, aw, bw = (z @ chol for z in (x, a, b))

    def residual(gains):
        return xw - aw * gains[:, :1] - bw * gains[:, 1:]

    def fit_basis(gains):
        target = residual(gains)
        _, directions = torch.linalg.eigh(target.T @ target)
        axes = directions[:, -plan["rank"]:].contiguous()
        return torch.linalg.solve_triangular(chol.T, axes, upper=True).T.contiguous().to(torch.bfloat16)

    def weigh(basis, coefficients, gains):
        approx = linear(coefficients, basis.T).float() + a * gains[:, :1] + b * gains[:, 1:]
        error = approx.to(torch.bfloat16).float() - x
        return {"euclidean": float(error.square().sum() / x.square().sum()),
                "response_weighted": float((error @ chol).square().sum() / xw.square().sum())}

    scores = {"physical_source": weigh(state[BASIS].to(device), state[COEFFICIENTS].to(device), original_gains)}
    gains = original_gains
    for step in range(plan["coefficient_updates"] + 1):
        basis = fit_basis(gains)
        axes, upper = torch.linalg.qr((basis.float() @ chol).T, mode="reduced")
        coeff = torch.linalg.solve_triangular(upper, (residual(gains) @ axes).T, upper=True).T.contiguous().to(torch.bfloat16)
        scores[f"basis_refit_{step}"] = weigh(basis, coeff, gains)
        if step < plan["coefficient_updates"]:
            gains = fit_gains(project_out(xw, axes), project_out(aw, axes), project_out(bw, axes), gains)

    OUT.mkdir(parents=True, exist_ok=True)
    for path in SOURCE.iterdir():
        if path.name not in (WORD, EXTRA, SECOND_PARENT):
            copyfile(path, OUT / path.name)
    state[BASIS], state[COEFFICIENTS] = basis.cpu(), coeff.cpu()
    count = sum(t.numel() for t in state.values()) + gains.numel()
    if count != plan["parameters"]:
        raise ValueError("Unexpected change in physical parameter budget")
    temporary = OUT / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(OUT / WORD)
    for index, name in enumerate((EXTRA, SECOND_PARENT)):
        save_file({"parents": refs[index]["parents"], "gain": gains[:, index].to(torch.bfloat16).cpu()}, OUT / name)
        new = load_file(OUT / name)
        if not torch.equal(new["parents"], refs[index]["parents"]) or not torch.equal(new["gain"], gains[:, index].cpu()):
            raise ValueError("Stored reference IDs or realized BF16 gain differ")
    with safe_open(OUT / WORD, framework="pt") as new, safe_open(SOURCE / WORD, framework="pt") as old:
        unchanged = set(old.keys()) - {BASIS, COEFFICIENTS}
        if set(old.keys()) != set(new.keys()) or any(not torch.equal(old.get_tensor(k), new.get_tensor(k)) for k in unchanged):
            raise ValueError("An unrelated native tensor changed")
        if any(not torch.equal(new.get_tensor(k), state[k]) for k in (BASIS, COEFFICIENTS)):
            raise ValueError("Stored factor values differ")
    proof = {
        "plan_sha256": digest(LOCK), "parameters": count, "untouched_native_tensors": len(unchanged),
        "changed_gains_per_table": (gains != original_gains).sum(0).tolist(), "tensor_errors": scores,
        "training_tokens": 0, "forward": 0, "backward": 0,
        "sha256": {name: digest(OUT / name) for name in (*plan["source"], "tokenizer.json")},
    }
    save(RECEIPT, proof)
    print(proof, flush=True)


@torch.inference_mode()
def evaluate(role, device):
    plan = locked()
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    if role == "teacher":
        for name, mark in plan["teacher_files"].items():
            verify(TEACHER / name, mark)
        model = load_checkpoint(TEACHER, device)
        expected = plan["teacher_parameters"]
    else:
        path, pins = SOURCE, plan["source"]
        if role == "joint_refit":
            proof = read(RECEIPT)
            verify(LOCK, proof["plan_sha256"])
            path, pins = OUT, proof["sha256"]
        for name, mark in pins.items():
            verify(path / name, mark)
        model = load_paired_parent_vocab(path, device)
        expected = plan["parameters"]
    if sum(t.numel() for t in model.parameters()) != expected:
        raise ValueError("Physical parameter budget changed after load")
    docs = {FRESH: [window for row in plan["fresh_c4"]["records"] for window in wiki_windows(row["id"], row["ids"], WINDOW)]}
    if role == "joint_refit":
        prior, last = read(PRIOR_LOCK), read(PREVIOUS_LOCK)
        for name, spec in prior["language"].items():
            docs[name] = list(sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"]))
        for name, source in (
            ("fresh_c4", read(PRIOR.with_name("olmo3_vocab_tail_parent") / "plan.json")["fresh"]),
            ("unseen_c4", read(METRIC_LOCK)["fresh"]), (PRIOR_FRESH, prior["c4"]), (PREVIOUS_FRESH, last["c4"]),
        ):
            docs[name] = [window for row in source["records"] for window in wiki_windows(row["id"], row["ids"], WINDOW)]
    results = {}
    with olmo_layer_rope(model):
        for name, values in docs.items():
            results[name] = score_task(model, list(batches(values, BATCH)), CHUNK, True)
            print(role, name, len(results[name]), flush=True)
    save(WORK / f"{role}.json", {"plan_sha256": digest(LOCK), "records": results})


def report():
    plan = locked()
    raw = {}
    for role in ROLES:
        data = read(WORK / f"{role}.json")
        verify(LOCK, data["plan_sha256"])
        raw[role] = defaultdict(list, data["records"])
    with (PREVIOUS / "per_document.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["role"] in ("teacher", "paired_rank384"):
                raw[row["role"]][row["cohort"]].append({"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row["nll"])})
    summary = []
    for ref in ROLES[:2]:
        rng = np.random.default_rng(SEED)
        for name in COHORTS:
            row, _ = result_row(name, "joint_refit", ref, raw["joint_refit"][name], raw[ref][name], rng, plan)
            summary.append(row)
    table(ROOT / "summary.csv", summary)
    table(ROOT / "per_document.csv", [
        {"role": role, "cohort": name, **row}
        for role, cohorts in raw.items() for name, rows in cohorts.items() for row in rows
    ])
    scores = {r["cohort"]: r["upper"] for r in summary if r["reference"] == "teacher"}
    peer = next(r["upper"] for r in summary if r["reference"] == "paired_rank384" and r["cohort"] == FRESH)
    result = {
        "plan_sha256": digest(LOCK), "teacher_upper": scores, "fresh_parent_upper": peer,
        "strict_text_pass": max(scores.values()) <= plan["gate"]["teacher_upper"] and peer <= plan["gate"]["fresh_parent_upper"],
        "raw_sha256": {role: digest(WORK / f"{role}.json") for role in ROLES},
    }
    save(ROOT / "decision.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "evaluate", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "build":
        build(torch.device(args.device))
    elif args.action == "evaluate":
        evaluate(args.role, args.device)
    else:
        report()
