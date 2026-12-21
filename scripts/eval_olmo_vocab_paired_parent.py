"""Replace part of an OLMo global vocabulary basis with two exact local parents."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_late_ffn import FRESH as PRIOR_FRESH
from eval_olmo_vocab_tail_late_ffn import LOCK as PRIOR_LOCK
from eval_olmo_vocab_tail_late_ffn import OUT as BASE
from eval_olmo_vocab_tail_late_ffn import PAST as OLDER
from eval_olmo_vocab_tail_late_ffn import ROOT as PRIOR
from eval_olmo_vocab_tail_late_ffn import WORK as PRIOR_WORK
from eval_olmo_vocab_tail_late_ffn import new_c4
from eval_olmo_vocab_tail_parent import BATCH, CHUNK, EXTRA, TEACHER, WINDOW
from eval_olmo_vocab_tail_parent_metric import LOCK as METRIC_LOCK
from eval_olmo_vocab_tail_parent_metric import first_block_metrics
from eval_olmo_vocab_tail_radius import (
    ANCHOR,
    BASIS,
    COEFFICIENTS,
    WORD,
    digest,
    read,
    result_row,
    seal,
    table,
    verify,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import SECOND_PARENT, load_paired_parent_vocab
from drydistill.olmo_vocab_parent import ParentResidualInput, load_parent_vocab

ROOT = PRIOR.with_name("olmo3_vocab_paired_parent")
WORK = PRIOR_WORK.with_name(ROOT.name)
OUT = WORK / "rank384_paired"
CONTROL = WORK / "rank384_single_control.safetensors"
LOCK, RECEIPT = ROOT / "plan.json", ROOT / "construction.json"
RANK = 384
PAST = (*OLDER, PRIOR_FRESH)
FRESH = "paired_parent_c4"
ROLES = ("teacher", "anchor", "single_rank384", "paired_rank384")
EMBED = "model.embed_tokens.weight"
SEED = 2026121973


def freeze():
    if LOCK.is_file():
        return locked()
    previous, built, metric = read(PRIOR_LOCK), read(PRIOR / "construction.json"), read(METRIC_LOCK)
    verify(PRIOR_LOCK, built["plan_sha256"])
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    c4, historical = new_c4(tok)
    for row in c4["records"]:
        row["id"] = row["id"].replace("olmo-vocab-late-ffn-", "olmo-vocab-paired-parent-")
    width = read(BASE / "config.json")["hidden_size"]
    rank = previous["new_rank"]
    tail = len(metric["selected_ids"])
    amount = (rank - RANK) * (width + tail)
    pins = (
        Path(__file__), Path("src/drydistill/olmo_vocab_paired_parent.py"),
        Path("src/drydistill/olmo_vocab_parent.py"), Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_rope.py"), PRIOR_LOCK, PRIOR / "construction.json", PRIOR / "per_document.csv",
        METRIC_LOCK, BASE / "config.json", BASE / "mapping.json", BASE / "tokenizer.json",
        Path("scripts/eval_olmo_vocab_tail_late_ffn.py"), Path("scripts/eval_olmo_vocab_tail_attention_metric.py"),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {
        "inputs": historical | {str(p): digest(p) for p in pins},
        "c4": c4, "prior_rank": rank, "rank": RANK, "metric": metric["metric"],
        "selected_ids": metric["selected_ids"], "settings": {"seed": SEED, "bootstrap": 10000},
        "anchor_sha256": built["weights"], "first_parent_sha256": previous["aux_sha256"],
        "teacher_files": previous["teacher_files"], "dense_anchor_sha256": metric["anchor"],
        "fitting": {"top": 8, "chunk": 256, "gain_clip": [0.0, 1.0]},
        "physical": {"teacher": previous["physical"]["teacher"], "anchor": built["parameters"],
                     "single_rank384": built["parameters"] - amount,
                     "paired_rank384": built["parameters"] - amount + tail},
        "gate": {"teacher_upper": 2.0, "fresh_anchor_upper": 0.1},
        "method": "Keep the parent map, original exact embeddings, output head, attention and all FFNs from the fixed "
                  "479-rank late FFN student. Keep the leading 384 shared modes. Find a second exact row using the "
                  "first-layer response metric after removing the shared subspace. Rerank eight candidates on exact "
                  "FP32 dots and realized BF16 nonnegative gain. Solve the same triangular least squares for both "
                  "single and paired residuals. No new text or data-dependent selection is used.",
    })


def locked():
    plan = read(LOCK)
    for name, mark in plan["inputs"].items():
        verify(Path(name), mark)
    return plan


def orthogonal_component(rows, basis):
    return rows - (rows @ basis) @ basis.T


def find_second(residual, dictionary, anchor_ids, top, chunk):
    lengths = dictionary.norm(dim=1)
    available = lengths > 0
    if available.sum().item() <= top:
        raise ValueError("Too few exact rows have nonzero residual components")
    scale = lengths.masked_fill(~available, 1)
    normalized = (dictionary / scale[:, None]).to(torch.bfloat16)
    reciprocal_squared = scale.square().reciprocal()
    selected, recovered = [], []
    for r, first in zip(residual.split(chunk), anchor_ids.split(chunk), strict=True):
        approx = r.to(torch.bfloat16) @ normalized.T
        approx.masked_fill_(~available, -float("inf"))
        approx.scatter_(1, first[:, None], -float("inf"))
        choices = approx.topk(top, dim=1).indices
        vectors = dictionary[choices]
        dots = torch.bmm(vectors, r.unsqueeze(-1)).squeeze(-1)
        inverse = reciprocal_squared[choices]
        gains = (dots * inverse).clamp(0, 1).to(torch.bfloat16).float()
        improvement = gains * (2 * dots - gains / inverse)
        chosen = improvement.argmax(dim=1, keepdim=True)
        selected.append(choices.gather(1, chosen).flatten())
        recovered.append(gains.gather(1, chosen).flatten())
    return torch.cat(selected), torch.cat(recovered)


@torch.inference_mode()
def build(device):
    plan = locked()
    verify(BASE / WORD, plan["anchor_sha256"])
    verify(BASE / EXTRA, plan["first_parent_sha256"])
    verify(ANCHOR / WORD, plan["dense_anchor_sha256"])
    state = load_file(BASE / WORD)
    first = load_file(BASE / EXTRA, device=str(device))
    width = state[BASIS].shape[1]
    if state[BASIS].size(0) != plan["prior_rank"] or state[COEFFICIENTS].size(1) != plan["prior_rank"]:
        raise ValueError("Frozen input vocabulary rank changed")
    metrics = first_block_metrics(state, read(ANCHOR / "config.json"), device)
    weights = plan["metric"]
    gram = (
        weights["identity"] * torch.eye(width, device=device)
        + weights["retained_weighted_query"] * metrics["q"]
        + weights["retained_weighted_key"] * metrics["k"]
        + weights["independent_head_value_output"] * metrics["ov"]
    )
    chol = torch.linalg.cholesky((gram + gram.T) * 0.5)
    basis = state[BASIS][-plan["rank"]:].contiguous().to(device)
    orthogonal, triangular = torch.linalg.qr((basis.float() @ chol).T, mode="reduced")
    exact = state[EMBED].to(device)
    first_rows = first["parents"].long()
    retained_metric = exact.float() @ chol
    dictionary = orthogonal_component(retained_metric, orthogonal)
    with safe_open(ANCHOR / WORD, framework="pt") as source:
        original = source.get_tensor(EMBED)[plan["selected_ids"]].to(device).float()
    one = original @ chol - retained_metric[first_rows] * first["gain"][:, None].float()
    fitting = plan["fitting"]
    second_rows, gain = find_second(
        orthogonal_component(one, orthogonal), dictionary, first_rows, fitting["top"], fitting["chunk"]
    )
    two = one - retained_metric[second_rows] * gain[:, None]

    def solve(y):
        return torch.linalg.solve_triangular(triangular, (y @ orthogonal).T, upper=True).T.contiguous().to(torch.bfloat16)

    control, paired = solve(one), solve(two)
    before = torch.nn.functional.linear(state[COEFFICIENTS].to(device), state[BASIS].to(device).T).float()
    anchor_vectors = exact[first_rows].float() * first["gain"][:, None].float()
    first_only = torch.nn.functional.linear(control, basis.T).float() + anchor_vectors
    two_anchors = torch.nn.functional.linear(paired, basis.T).float() + anchor_vectors + exact[second_rows].float() * gain[:, None]
    before = before + anchor_vectors
    magnitude, metric_magnitude = original.square().sum(), (original @ chol).square().sum()
    errors = {}
    for tag, approx in (("anchor", before), ("single_rank384", first_only), ("paired_rank384", two_anchors)):
        error = approx.to(torch.bfloat16).float() - original
        errors[tag] = {
            "euclidean": float(error.square().sum() / magnitude),
            "response_weighted": float((error @ chol).square().sum() / metric_magnitude),
        }
    state[BASIS] = basis.cpu()
    state[COEFFICIENTS] = paired.cpu()
    base_count = sum(p.numel() for p in state.values())
    total = base_count + first["gain"].numel() + gain.numel()
    if total != plan["physical"]["paired_rank384"]:
        raise ValueError("Unexpected real parameter cost of the second parent")
    OUT.mkdir(parents=True, exist_ok=True)
    for file in BASE.iterdir():
        if file.name not in (WORD, "mapping.json"):
            copyfile(file, OUT / file.name)
    save(OUT / "mapping.json", {
        **read(BASE / "mapping.json"), "parameters": base_count, "effective_parameters": total, "plan_sha256": digest(LOCK),
    })
    temporary = OUT / "packing.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(OUT / WORD)
    save_file({"parents": second_rows.to(torch.int32).cpu(), "gain": gain.to(torch.bfloat16).cpu()}, OUT / SECOND_PARENT)
    save_file({"coefficients": control.cpu()}, CONTROL)
    with safe_open(OUT / WORD, framework="pt") as new, safe_open(BASE / WORD, framework="pt") as old:
        unchanged = set(old.keys()) - {BASIS, COEFFICIENTS}
        if set(new.keys()) != set(old.keys()) or not all(
            torch.equal(old.get_tensor(k), new.get_tensor(k)) for k in unchanged
        ) or not all(torch.equal(state[k], new.get_tensor(k)) for k in (BASIS, COEFFICIENTS)):
            raise ValueError("Checkpoint has an unplanned physical difference")
    verify(OUT / EXTRA, plan["first_parent_sha256"])
    receipt = {
        "plan_sha256": digest(LOCK), "parameters": total, "tensor_errors": errors, "untouched_native_tensors": len(unchanged),
        "nonzero_second_gains": int(gain.count_nonzero()),
        "mean_second_gain": float(gain.mean()), "training_tokens": 0, "forwards": 0, "backwards": 0,
        "sha256": {name: digest(OUT / name) for name in (WORD, EXTRA, SECOND_PARENT, "config.json", "mapping.json")},
        "rank_control_sha256": digest(CONTROL),
    }
    save(RECEIPT, receipt)
    print("sealed paired row format", receipt, flush=True)


@torch.inference_mode()
def evaluate(role, device):
    plan = locked()
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    if role == "teacher":
        for name, mark in plan["teacher_files"].items():
            verify(TEACHER / name, mark)
        model = load_checkpoint(TEACHER, device)
    elif role == "anchor":
        verify(BASE / WORD, plan["anchor_sha256"])
        verify(BASE / EXTRA, plan["first_parent_sha256"])
        model = load_parent_vocab(BASE, device)
    else:
        receipt = read(RECEIPT)
        verify(LOCK, receipt["plan_sha256"])
        for name, mark in receipt["sha256"].items():
            verify(OUT / name, mark)
        model = load_paired_parent_vocab(OUT, device)
        if role == "single_rank384":
            verify(CONTROL, receipt["rank_control_sha256"])
            current = model.get_input_embeddings()
            current.tail.coefficients = nn.Parameter(load_file(CONTROL, device=str(device))["coefficients"], requires_grad=False)
            model.set_input_embeddings(ParentResidualInput(current.tail, current.parents, current.gain))
    if sum(t.numel() for t in model.parameters()) != plan["physical"][role]:
        raise ValueError("Real trainable and frozen parameter inventory changed")
    docs = {FRESH: [
        window for row in plan["c4"]["records"] for window in wiki_windows(row["id"], row["ids"], WINDOW)
    ]}
    if role not in ("teacher", "anchor"):
        prior = read(PRIOR_LOCK)
        for name, spec in prior["language"].items():
            docs[name] = list(sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"]))
        for name, source in (
            ("fresh_c4", read(PRIOR.with_name("olmo3_vocab_tail_parent") / "plan.json")["fresh"]),
            ("unseen_c4", read(METRIC_LOCK)["fresh"]),
            (PRIOR_FRESH, prior["c4"]),
        ):
            docs[name] = [window for row in source["records"] for window in wiki_windows(row["id"], row["ids"], WINDOW)]
    results = {}
    with olmo_layer_rope(model):
        for name, seqs in docs.items():
            results[name] = score_task(model, list(batches(seqs, BATCH)), CHUNK, True)
            print(role, name, len(results[name]), flush=True)
            save(WORK / f"{role}.partial.json", {"protocol": digest(LOCK), "records": results})
    (WORK / f"{role}.partial.json").replace(WORK / f"{role}.json")


def report():
    plan = locked()
    scores = {}
    for role in ROLES:
        current = read(WORK / f"{role}.json")
        verify(LOCK, current["protocol"])
        scores[role] = defaultdict(list, current["records"])
    with (PRIOR / "per_document.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["role"] in ("restored", "teacher"):
                name = "anchor" if row["role"] == "restored" else "teacher"
                scores[name][row["cohort"]].append({"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row["nll"])})
    summary = []
    for a, b in (
        ("paired_rank384", "teacher"), ("paired_rank384", "anchor"), ("paired_rank384", "single_rank384"),
        ("single_rank384", "anchor"), ("anchor", "teacher"),
    ):
        rng = np.random.default_rng(SEED)
        for cohort in (*PAST, FRESH):
            row, _ = result_row(cohort, a, b, scores[a][cohort], scores[b][cohort], rng, plan)
            summary.append(row)
    table(ROOT / "summary.csv", summary)
    table(ROOT / "per_document.csv", [
        {"role": role, "cohort": cohort, **row}
        for role, groups in scores.items() for cohort, rows in groups.items() for row in rows
    ])
    upper = {r["cohort"]: r["upper"] for r in summary if r["role"] == "paired_rank384" and r["reference"] == "teacher"}
    peer = next(r["upper"] for r in summary if r["role"] == "paired_rank384" and r["reference"] == "anchor"
                and r["cohort"] == FRESH)
    decision = {
        "plan_sha256": digest(LOCK), "paired_teacher_upper": upper, "fresh_vs_anchor_upper": peer,
        "strict_pass": max(upper.values()) <= plan["gate"]["teacher_upper"] and peer <= plan["gate"]["fresh_anchor_upper"],
        "raw_sha256": {r: digest(WORK / f"{r}.json") for r in ROLES},
    }
    save(ROOT / "decision.json", decision)
    print(decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "evaluate", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "build":
        build(torch.device(args.device))
    elif args.action == "evaluate":
        if not args.role:
            parser.error("Evaluation requires --role")
        evaluate(args.role, torch.device(args.device))
    else:
        {"freeze": freeze, "report": report}[args.action]()
