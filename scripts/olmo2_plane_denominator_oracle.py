"""Separate OLMo 2 moment-mask damage from RMS denominator approximation."""

import argparse
import json
from pathlib import Path

import torch
from olmo2_plane_validation import load_checkpoint
from report_query_frontier import relative
from safetensors.torch import safe_open
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task


@torch.inference_mode()
def run(args):
    metadata, saved = read_run(args.reference / args.task / "teacher")
    protocol, corpus = metadata["protocol"], metadata["data"][args.task]
    receipt = json.loads((args.moment / "mapping.json").read_text())
    model_path = args.moment / "model.safetensors"
    if (receipt["mode"] != "moment" or receipt["model_sha256"] != sha256(model_path)
            or receipt["source_sha256"] != sha256(args.teacher / "source.json")
            or protocol["scorer"] != sha256("src/drydistill/eval_score.py")
            or protocol["loader"] != sha256("scripts/olmo2_plane_validation.py")
            or corpus["sha256"] != sha256(args.data / f"{args.task}.jsonl")):
        raise ValueError("The moment mask or OLMo 2 development inputs changed")
    tokenizer = Tokenizer.from_file(str(args.teacher / "tokenizer.json"))
    inputs = task_inputs(args.data, args.task, tokenizer, {"context_length": protocol["context_length"]},
                         {"tokens_per_batch": protocol["tokens_per_batch"]}, None)
    model = load_checkpoint(args.teacher, args.device)
    with safe_open(model_path, framework="pt", device="cpu") as weights:
        for layer, block in enumerate(model.model.layers):
            for role in ("q", "k"):
                name = f"model.layers.{layer}.self_attn.{role}_norm.weight"
                gain = getattr(block.self_attn, role + "_norm").weight
                gain.copy_(weights.get_tensor(name))
    rows = score_task(model, inputs, protocol["logits_chunk"], protocol["fused_cross_entropy"])
    teacher = saved[args.task]
    if [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in teacher]:
        raise ValueError("Unpaired evaluation documents")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "original_denominator.jsonl", rows, lines=True)
    ppl, delta, low, high = relative(rows, teacher)
    summary = {"task": args.task, "moment_model_sha256": receipt["model_sha256"], "original_denominator_ppl": ppl,
               "relative_percent": delta, "low": low, "high": high, "protocol": protocol, "data": corpus}
    save(args.output / "summary.json", summary)
    print(f"{args.task}: PPL {ppl:.5f}, change {delta:+.4f}% [{low:+.4f}%, {high:+.4f}%]", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo2-7b"))
    parser.add_argument("--moment", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("results/olmo2_plane_validation"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    run(parser.parse_args())
