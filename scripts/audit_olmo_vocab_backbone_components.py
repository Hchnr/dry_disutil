"""Locate the paired-parent student's C4 cost within its compact backbone."""

import argparse
import csv
from pathlib import Path
from types import MethodType

import audit_olmo_vocab_backbone_factorial as factorial
import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn.functional import linear

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences
from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab

ROOT = factorial.ROOT / "components"
WORK = factorial.WORK / "components"
LOCK = ROOT / "plan.json"
ROLES = ("exact_ffn", "exact_qk", "exact_qk_energy")
SEED = 2026121986


def freeze():
    if LOCK.is_file():
        return locked()
    base = factorial.locked()
    files = (Path(__file__), Path(factorial.__file__), factorial.LOCK, factorial.ROOT / "per_document.csv",
             Path("src/drydistill/fusion_export.py"), Path("src/drydistill/query_compact.py"))
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    return factorial.seal(LOCK, {
        **base, "inputs": base["inputs"] | {str(f): factorial.digest(f) for f in files},
        "purpose": "A diagnostic over the original difficult C4 with identical paired input and frozen head. "
                   "Independently restore exact FFNs, exact Q/K projections and gains, or only the omitted Q/K "
                   "square sum. The energy arm retains current compact live projections and zero gain mask.",
        "settings": {"bootstrap": 10000, "seed": SEED},
    })


def locked():
    plan = factorial.read(LOCK)
    for path, mark in plan["inputs"].items():
        factorial.verify(Path(path), mark)
    return plan


def exact_linear(weight):
    with torch.device("meta"):
        layer = nn.Linear(weight.size(1), weight.size(0), bias=False)
    layer.weight = nn.Parameter(weight, requires_grad=False)
    return layer


def restore_ffn(model, teacher, device):
    count = 0
    for index, layer in enumerate(model.model.layers):
        if layer.mlp.gate_proj.out_features == model.config.intermediate_size:
            continue
        for name in ("gate_proj", "up_proj", "down_proj"):
            weight = teacher.tensor(f"model.layers.{index}.mlp.{name}.weight", device)
            setattr(layer.mlp, name, exact_linear(weight))
        layer.mlp.intermediate_size = model.config.intermediate_size
        count += 1
    return count


def restore_attention(model, teacher, device, energy_only):
    count = 0
    for index, layer in enumerate(model.model.layers):
        for axis in ("q", "k"):
            prefix = f"model.layers.{index}.self_attn.{axis}"
            weight = teacher.tensor(prefix + "_proj.weight", device)
            proj = getattr(layer.self_attn, axis + "_proj")
            if energy_only:
                keep = torch.ones(weight.size(0), dtype=torch.bool, device=device)
                keep[proj.keep] = False
                dropped = keep.nonzero().flatten()
                native = proj.forward

                def exact(self, hidden, weight=weight, dropped=dropped, native=native):
                    out = native(hidden)
                    values = linear(hidden, weight).index_select(-1, dropped).float()
                    out[..., self.energy_slot] = values.square().sum(-1).sqrt().to(out.dtype)
                    return out

                gain = getattr(layer.self_attn, axis + "_norm").weight
                if bool(gain[proj.energy_slot]) or not len(dropped):
                    raise ValueError("The exact energy would occupy a live attention coordinate")
                proj.forward = MethodType(exact, proj)
            else:
                setattr(layer.self_attn, axis + "_proj", exact_linear(weight))
                norm = getattr(layer.self_attn, axis + "_norm")
                norm.weight = nn.Parameter(teacher.tensor(prefix + "_norm.weight", device), requires_grad=False)
            count += 1
    return count


@torch.inference_mode()
def evaluate(role, device):
    plan = locked()
    for root, pins in ((factorial.TEACHER, plan["teacher_files"]), (factorial.SOURCE, plan["student_files"])):
        for name, mark in pins.items():
            factorial.verify(root / name, mark)
    model = load_paired_parent_vocab(factorial.SOURCE, device)
    teacher = Weights(factorial.TEACHER)
    if role == "exact_ffn":
        count = restore_ffn(model, teacher, device)
    else:
        count = restore_attention(model, teacher, device, role == "exact_qk_energy")
    spec = plan["dataset"]
    tokenizer = Tokenizer.from_file(str(factorial.SOURCE / "tokenizer.json"))
    doc = sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"])
    with olmo_layer_rope(model):
        rows = score_task(model, list(batches(doc, factorial.BATCH)), factorial.CHUNK, True)
    save(WORK / f"{role}.json", {"plan_sha256": factorial.digest(LOCK), "records": rows, "restored_modules": count})
    print(role, len(rows), count, flush=True)


def report():
    plan = locked()
    roles = ("teacher", "paired_rank384", "dense_paired_input")
    data = {role: [] for role in roles}
    with (factorial.ROOT / "per_document.csv").open() as stream:
        for row in csv.DictReader(stream):
            for role in roles:
                data[role].append({"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row[role])})
    comparisons = []
    for role in ROLES:
        raw = factorial.read(WORK / f"{role}.json")
        factorial.verify(LOCK, raw["plan_sha256"])
        data[role] = raw["records"]
        for ref in roles:
            estimate, _ = factorial.result_row(factorial.COHORT, role, ref, data[role], data[ref], np.random.default_rng(SEED), plan)
            comparisons.append(estimate)
    factorial.table(ROOT / "summary.csv", comparisons)
    factorial.table(ROOT / "per_document.csv", [{"role": role, **row} for role, rows in data.items() for row in rows])
    save(ROOT / "audit.json", {"plan_sha256": factorial.digest(LOCK),
                               "raw_sha256": {role: factorial.digest(WORK / f"{role}.json") for role in ROLES}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "evaluate":
        evaluate(args.role, args.device)
    else:
        report()
