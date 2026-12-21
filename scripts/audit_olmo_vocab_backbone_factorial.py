"""Cross exact and compressed inputs with dense and compact OLMo backbones."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from compression_nll import load_checkpoint
from eval_olmo_vocab_joint_refit import (
    BASIS,
    BATCH,
    CHUNK,
    COEFFICIENTS,
    EMBED,
    EXTRA,
    PREVIOUS,
    PREVIOUS_LOCK,
    PREVIOUS_RECEIPT,
    PREVIOUS_WORK,
    PRIOR_LOCK,
    SECOND_PARENT,
    SOURCE,
    TEACHER,
    WORD,
    digest,
    read,
    result_row,
    seal,
    table,
    verify,
)
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import PairedParentResidualInput, load_paired_parent_vocab
from drydistill.qwen_vocab_subspace import SubspaceInput

ROOT = PREVIOUS / "backbone_factorial"
WORK = PREVIOUS_WORK / "backbone_factorial"
LOCK = ROOT / "plan.json"
HYBRIDS = ("compact_exact_input", "dense_paired_input")
COHORT = "c4"
SEED = 2026121983


def freeze():
    if LOCK.is_file():
        return locked()
    previous, weights, prior = read(PREVIOUS_LOCK), read(PREVIOUS_RECEIPT), read(PRIOR_LOCK)
    verify(PREVIOUS_LOCK, weights["plan_sha256"])
    spec = prior["language"][COHORT]
    source = Path(spec["dir"]) / f"{spec['task']}.jsonl"
    index = TEACHER / "model.safetensors.index.json"
    pins = (
        Path(__file__), PREVIOUS_LOCK, PREVIOUS_RECEIPT, PRIOR_LOCK, PREVIOUS / "per_document.csv", index,
        source, SOURCE / "tokenizer.json", Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/olmo_rope.py"),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {
        "inputs": {str(path): digest(path) for path in pins}, "teacher_files": previous["teacher_files"],
        "student_files": weights["sha256"], "selected_ids": previous["selected_ids"], "dataset": spec,
        "teacher_embedding_shard": read(index)["weight_map"][EMBED],
        "settings": {"bootstrap": 10000, "seed": SEED},
        "purpose": "Four-way posthoc diagnosis for the earlier failed C4 cohort. Do not use these scores to select "
                   "a candidate. Swap only the input embedding implementation; preserve the body and full head.",
    })


def locked():
    data = read(LOCK)
    for path, mark in data["inputs"].items():
        verify(Path(path), mark)
    return data


def packed_input(device):
    with safe_open(SOURCE / WORD, framework="pt", device=device) as file:
        weight, basis, coeff = (nn.Parameter(file.get_tensor(name), requires_grad=False) for name in (EMBED, BASIS, COEFFICIENTS))
    mapping = torch.tensor(read(SOURCE / "mapping.json")["logical_rows"], device=device)
    factors = SubspaceInput(weight, basis, coeff, mapping)
    first, second = [load_file(SOURCE / name, device=device) for name in (EXTRA, SECOND_PARENT)]
    return PairedParentResidualInput(factors, first["parents"], first["gain"], second["parents"], second["gain"])


@torch.inference_mode()
def evaluate(role, device):
    plan = locked()
    for root, pins in ((TEACHER, plan["teacher_files"]), (SOURCE, plan["student_files"])):
        for name, mark in pins.items():
            verify(root / name, mark)
    if role == "compact_exact_input":
        model = load_paired_parent_vocab(SOURCE, device)
        with safe_open(TEACHER / plan["teacher_embedding_shard"], framework="pt", device=device) as teacher:
            exact = nn.Embedding.from_pretrained(teacher.get_tensor(EMBED), freeze=True)
        model.set_input_embeddings(exact)
    else:
        model = load_checkpoint(TEACHER, device)
        model.set_input_embeddings(packed_input(device))
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    spec = plan["dataset"]
    cohort = list(sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"]))
    counts = {}
    tail = set(plan["selected_ids"])
    for row in cohort:
        counts[row.item] = counts.get(row.item, 0) + sum(token in tail for token in row.ids)
    with olmo_layer_rope(model):
        rows = score_task(model, list(batches(cohort, BATCH)), CHUNK, True)
    save(WORK / f"{role}.json", {"plan_sha256": digest(LOCK), "records": rows, "tail_input_counts": counts})
    print(role, len(rows), flush=True)


def report():
    plan = locked()
    rows = {role: [] for role in ("teacher", "paired_rank384", *HYBRIDS)}
    with (PREVIOUS / "per_document.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["cohort"] == COHORT and row["role"] in rows:
                rows[row["role"]].append({"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row["nll"])})
    counts = {}
    raw = {}
    for role in HYBRIDS:
        path = WORK / f"{role}.json"
        data = read(path)
        verify(LOCK, data["plan_sha256"])
        raw[role] = digest(path)
        if counts and counts != data["tail_input_counts"]:
            raise ValueError("Input exposure counts differ across hybrid arms")
        counts = data["tail_input_counts"]
        rows[role] = data["records"]
    comparisons = []
    for a, b in (
        ("paired_rank384", "teacher"), ("compact_exact_input", "teacher"), ("dense_paired_input", "teacher"),
        ("paired_rank384", "compact_exact_input"), ("paired_rank384", "dense_paired_input"),
    ):
        estimate, _ = result_row(COHORT, a, b, rows[a], rows[b], np.random.default_rng(SEED), plan)
        comparisons.append(estimate)
    match = {role: {r["id"]: r["nll"] for r in values} for role, values in rows.items()}
    records = [{"id": r["id"], "tokens": r["tokens"], "tail_inputs": counts[r["id"]],
                **{role: v[r["id"]] for role, v in match.items()}} for r in rows["teacher"]]
    zero = [r for r in records if r["tail_inputs"] == 0]
    dose = np.asarray([r["paired_rank384"] - r["teacher"] for r in records])
    positive = np.maximum(dose, 0)
    summary = {
        "plan_sha256": digest(LOCK), "raw_sha256": raw, "documents": len(records),
        "tail_input_count": sum(counts.values()), "zero_tail_documents": len(zero),
        "zero_tail_input_swap_exact_counts": {"dense": sum(r["teacher"] == r["dense_paired_input"] for r in zero),
                                               "compact": sum(r["paired_rank384"] == r["compact_exact_input"] for r in zero)},
        "top_three_share_of_positive_nll_change": float(np.sort(positive)[-3:].sum() / positive.sum()),
        "zero_tail_share_of_raw_nll_change": float(sum(r["paired_rank384"] - r["teacher"] for r in zero) / dose.sum()),
    }
    table(ROOT / "summary.csv", comparisons)
    table(ROOT / "per_document.csv", records)
    save(ROOT / "audit.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate", "report"))
    parser.add_argument("--role", choices=HYBRIDS)
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "evaluate":
        evaluate(args.role, args.device)
    else:
        report()
