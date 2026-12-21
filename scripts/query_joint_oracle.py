"""Isolate the RMS repair, Q/K masking, and FFN slicing effects in a frozen student."""

import argparse
import json
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative
from report_query_frontier import save as save_csv
from tokenizers import Tokenizer
from torch import nn

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights


def dense_layer(source, device):
    projection = nn.Linear(source.shape[1], source.shape[0], bias=False, device="meta", dtype=source.dtype)
    projection.weight = nn.Parameter(source.to(device), requires_grad=False)
    return projection


def restore_qk(model, teacher):
    backups = []
    for i, block in enumerate(model.model.layers):
        for role in ("q", "k"):
            attention = block.self_attn
            key = f"model.layers.{i}.self_attn.{role}"
            projection_name = role + "_proj"
            projection = getattr(attention, projection_name)
            gain = getattr(attention, role + "_norm").weight
            backups.append((attention, projection_name, projection, gain, gain.detach().clone(),
                            teacher[key + "_norm.weight"]))
            setattr(attention, projection_name, dense_layer(teacher[key + "_proj.weight"], projection.weight.device))
    return backups


def restore_ffn(model, teacher):
    full_width = model.config.intermediate_size
    for i, block in enumerate(model.model.layers):
        if block.mlp.gate_proj.weight.shape[0] == full_width:
            continue
        for role in ("gate_proj", "up_proj", "down_proj"):
            prior = getattr(block.mlp, role)
            weight = teacher[f"model.layers.{i}.mlp.{role}.weight"]
            setattr(block.mlp, role, dense_layer(weight, prior.weight.device))


def prepare(args):
    plan = json.loads(args.plan.read_text())
    receipt = json.loads((args.student / "mapping.json").read_text())
    if receipt["model_sha256"] != plan["student_model_sha256"] or sha256(args.student / "model.safetensors") != receipt["model_sha256"]:
        raise ValueError("The source checkpoint differs from the fixed intervention plan")
    teacher_meta, teacher_results = read_run(args.reference / args.task / "teacher")
    source_meta, source_results = read_run(args.reference / args.task / "historycorrffn2048")
    protocol, corpus = teacher_meta["protocol"], teacher_meta["data"][args.task]
    tokenizer_path = args.student / "tokenizer.json"
    if (source_meta["source_hashes"]["mapping.json"] != sha256(args.student / "mapping.json")
            or protocol != source_meta["protocol"]
            or protocol["scorer"] != sha256("src/drydistill/eval_score.py")
            or protocol["olmo_layer_rope"] != sha256("src/drydistill/olmo_rope.py")
            or sha256(tokenizer_path) != teacher_meta["tokenizer_sha256"]
            or sha256(args.data / f"{args.task}.jsonl") != corpus["sha256"]):
        raise ValueError("Expected the unchanged shift54 development scoring protocol")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prepared = task_inputs(args.data, args.task, tokenizer, {"context_length": protocol["context_length"]},
                           {"tokens_per_batch": protocol["tokens_per_batch"]}, None)
    return receipt, protocol, corpus, prepared, teacher_results[args.task], source_results[args.task]


@torch.inference_mode()
def run(args):
    receipt, protocol, corpus, prepared, teacher_rows, student_rows = prepare(args)
    expected = [(row["id"], row["tokens"]) for row in teacher_rows]
    if [(row["id"], row["tokens"]) for row in student_rows] != expected:
        raise ValueError("The reference student and teacher use different inputs")
    args.output.mkdir(parents=True, exist_ok=False)
    teacher = read_weights(args.teacher)
    model = load_checkpoint(args.student, args.device)
    records, sizes = {}, {}

    def evaluate(name):
        rows = score_task(model, prepared, protocol["logits_chunk"], protocol["fused_cross_entropy"])
        if [(row["id"], row["tokens"]) for row in rows] != expected:
            raise ValueError(f"Scoring cohort changed for {name}")
        records[name] = rows
        sizes[name] = sum(p.numel() for p in model.parameters())
        save(args.output / (name + ".jsonl"), rows, lines=True)
        print(f"{name}: scored {len(rows)} documents, parameters={sizes[name]}", flush=True)

    backups = restore_qk(model, teacher)
    with olmo_layer_rope(model):
        evaluate("original_denominator")
        for _module, _name, _projection, gain, _masked, original in backups:
            gain.copy_(original)
        evaluate("ffn_only")
        for module, name, projection, gain, masked, _original in backups:
            setattr(module, name, projection)
            gain.copy_(masked)
        restore_ffn(model, teacher)
        evaluate("qk_only")

    summary = []
    for name, rows in records.items():
        for reference, prior in (("teacher", teacher_rows), ("joint", student_rows)):
            ppl, change, low, high = relative(rows, prior)
            summary.append({"task": args.task, "intervention": name, "reference": reference, "ppl": ppl,
                            "relative_percent": change, "low": low, "high": high, "parameters": sizes[name]})
    save_csv(args.output / "summary.csv", summary)
    save(args.output / "run.json", {"plan_sha256": sha256(args.plan), "protocol": protocol, "data": corpus,
                                    "intervention_files": {name: sha256(args.output / (name + ".jsonl"))
                                                           for name in records},
                                    "student_model_sha256": receipt["model_sha256"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("results/query_history_cross_ffn_shift54"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    run(parser.parse_args())
