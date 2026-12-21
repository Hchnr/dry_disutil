"""Score removed Q/K gains with the dense source projection and original RMS denominators."""

import argparse
import csv
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope


@torch.inference_mode()
def run(args):
    task = "wiki_pg19_validation"
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    net = load_checkpoint(args.source, args.device)
    cfg = {"context_length": 2048}
    prepared = task_inputs(args.data, task, tokenizer, cfg, {"tokens_per_batch": 16384}, None)
    truth = read_run(args.teacher_records)[1][task]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for checkpoint in args.checkpoints:
        with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as model:
            for i, layer in enumerate(net.model.layers):
                for proj in ("q", "k"):
                    key = f"model.layers.{i}.self_attn.{proj}_norm.weight"
                    getattr(layer.self_attn, f"{proj}_norm").weight.copy_(model.get_tensor(key).to(args.device))
        with olmo_layer_rope(net, args.olmo_layer_rope):
            rows = score_task(net, prepared, 4096, True)
        if [row["id"] for row in rows] != [row["id"] for row in truth]:
            raise ValueError("Unpaired diagnosis")
        save(args.output / (checkpoint.name + ".jsonl"), rows, lines=True)
        ppl, delta, low, high = relative(rows, truth)
        summary.append({"mask": checkpoint.name, "ppl": ppl, "delta_ppl_percent": delta,
                        "ci_low_percent": low, "ci_high_percent": high})
    with (args.output / "summary.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--source", type=Path, default=Path("artifacts/weight_moments_scaling_near/olmo-base_10880_depth"))
    parser.add_argument("--teacher-records", type=Path,
                        default=Path("results/weight_moments_scaling/wiki_pg19_validation/teacher"))
    parser.add_argument("--data", type=Path, default=Path("data/pg19"))
    parser.add_argument("--output", type=Path, default=Path("results/query_compact_frontier_oracle"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--olmo-layer-rope", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
