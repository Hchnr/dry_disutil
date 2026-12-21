"""Compare rounded merges to the exact FP32 mean on frozen generation prompts."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights
from drydistill.generation import FORMAL, load_rows, prompt

VARIANTS = ("mean", "delta-round-mean", "delta-stochastic-mean")


def fixed_prompts(cfg, examples, continuation):
    tokenizer = Tokenizer.from_file(cfg["tokenizer"])
    history_file = Path("results/generation/mean/formal.jsonl")
    history = {r["id"]: r["text"] for r in map(json.loads, history_file.read_text().splitlines())}
    samples = []
    for task in FORMAL:
        rows = load_rows(task)
        for i in range(examples):
            row = rows[i * len(rows) // examples]
            ids = tokenizer.encode(prompt(row, cfg)[0], add_special_tokens=False).ids
            answer = tokenizer.encode(history[row["id"]], add_special_tokens=False).ids[:continuation]
            samples.append((task, row["id"], ids + answer, len(ids) - 1))
    return samples


@torch.inference_mode()
def set_weights(model, *checkpoints):
    params = dict(model.named_parameters())
    if any(set(params) != set(checkpoint.keys) for checkpoint in checkpoints):
        raise ValueError("incompatible checkpoint hierarchy")
    for name, parameter in params.items():
        parameter.copy_(checkpoints[0].tensor(name, parameter.device))
        if len(checkpoints) == 2:
            if parameter.dtype != torch.float32:
                raise ValueError("the exact mean requires FP32 model weights")
            parameter.add_(checkpoints[1].tensor(name, parameter.device)).mul_(0.5)


@torch.inference_mode()
def collect(model, samples, device):
    out = []
    for _, _, tokens, offset in samples:
        ids = torch.tensor(tokens, device=device)[None]
        keep = torch.arange(offset, len(tokens), device=device)
        causal = model(input_ids=ids, use_cache=False, logits_to_keep=keep)
        out.append(causal.logits[0].float().cpu())
    return out


def summarize(ref, pred):
    log_p = ref.log_softmax(-1)
    log_q = pred.log_softmax(-1)
    losses = (log_p.exp() * (log_p - log_q)).sum(-1)
    logits_l2 = ((pred - ref).square().mean(-1)).sqrt()
    tokens = ref.argmax(dim=-1) == pred.argmax(dim=-1)
    return {
        "positions": len(tokens),
        "prefill_top1_agree": int(tokens[0]),
        "top1_agrees": int(tokens.sum()),
        "logits_rmse_prefill": logits_l2[0].item(),
        "logits_rmse_mean": logits_l2.mean().item(),
        "kl_prefill_nats": losses[0].item(),
        "kl_mean_nats": losses.mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/delta_geometry/logits.csv"))
    parser.add_argument("--export", type=Path, default=Path("/tmp/dry_disutil_rounding_20261218"))
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--continuation", type=int, default=32)
    args = parser.parse_args()
    if args.examples <= 0 or args.continuation < 0:
        parser.error("examples must be positive and continuation nonnegative")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(args.device)
    cfg = json.loads(Path("configs/generation.json").read_text())
    samples = fixed_prompts(cfg, args.examples, args.continuation)
    mean_path = Path("artifacts/f/mean")
    math, code = (Weights(Path("data/models") / name) for name in ("olmo-math", "olmo-code"))
    model = AutoModelForCausalLM.from_pretrained(
        mean_path,
        dtype=torch.float32,
        device_map={"": args.device},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    start = time.perf_counter()
    set_weights(model, math, code)
    reference = collect(model, samples, args.device)
    print("exact FP32 mean", time.perf_counter() - start, flush=True)
    stats = []
    for dtype in (torch.float32, torch.bfloat16):
        if dtype == torch.bfloat16:
            model.to(dtype=dtype)
        for name in VARIANTS:
            set_weights(model, Weights(mean_path if name == "mean" else args.export / name))
            samples_logits = collect(model, samples, args.device)
            for (task, sample, _, _), ref, pred in zip(samples, reference, samples_logits, strict=True):
                stats.append(
                    {
                        "model": name,
                        "compute": str(dtype).split(".")[-1],
                        "task": task,
                        "id": sample,
                        **summarize(ref, pred),
                    }
                )
            print(name, dtype, time.perf_counter() - start, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=list(stats[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(stats)


if __name__ == "__main__":
    main()
