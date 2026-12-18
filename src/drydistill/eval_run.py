"""Collect per-item scores without inspecting task aggregates.

Run with PYTHONPATH=src python -m drydistill.eval_run --family s --models NAME=PATH ...
Each invocation can handle multiple checkpoints and shares only the fixed inputs.
The command never adapts a checkpoint or changes a prompt using the test labels.
"""

import argparse
import gc
import json
import platform
import statistics
import time
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from .eval_data import sha256
from .eval_score import batches, score_task, sequences


def save(path, obj, lines=False):
    temp = path.with_suffix(path.suffix + ".part")
    if lines:
        text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in obj)
    else:
        text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temp.write_text(text, encoding="utf8")
    temp.replace(path)


@torch.inference_mode()
def benchmark(model, cfg):
    """Batch-1 greedy decoding with the model's KV cache, fixed synthetic input."""
    device = model.get_input_embeddings().weight.device
    tokens = torch.arange(cfg["prefill_tokens"], device=device)[None] % model.config.vocab_size
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    ttft, decode = [], []
    for rep in range(cfg["warmup_runs"] + cfg["measurement_runs"]):
        t0 = time.perf_counter()
        out = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        for _ in range(cfg["decode_steps"]):
            out = model(input_ids=token, past_key_values=out.past_key_values,
                        use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        if rep >= cfg["warmup_runs"]:
            ttft.append(1e3 * (t1 - t0))
            decode.append(cfg["decode_steps"] / (t2 - t1))
        del out, token
    return {"ttft_ms": statistics.median(ttft), "tokens_per_second": statistics.median(decode),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "runs_ttft_ms": ttft, "runs_tokens_per_second": decode,
            "input": "batch=1, ids=arange % vocab, no tokenizer, greedy, KV cache",
            **{k: cfg[k] for k in ["prefill_tokens", "decode_steps", "warmup_runs", "measurement_runs"]}}


def task_inputs(folder, task, tokenizer, cfg, limits, limit):
    prepared = list(batches(sequences(folder, task, tokenizer, cfg["context_length"], limit),
                            limits["tokens_per_batch"]))
    return prepared


def wait_for_files(model_path, flag, deadline):
    target = model_path / (flag or "config.json")
    while not target.is_file():
        if time.monotonic() >= deadline:
            raise FileNotFoundError(target)
        time.sleep(5)


def manifest(args, cfg, family):
    root = args.data
    data = json.loads((root / "manifest.json").read_text())
    for task in cfg["tasks"]:
        if sha256(root / f"{task}.jsonl") != data[task]["sha256"]:
            raise ValueError(f"input dataset modified: {task}")
    return {"protocol": cfg, "tokenizer_sha256": sha256(cfg["tokenizer"][family]),
            "data": {task: data[task] for task in cfg["tasks"]},
            "nll_backend": "flash_attn" if args.fused else "torch", "limit": args.limit,
            "scorer_hashes": {p.name: sha256(p) for p in
                              (Path(__file__).with_name(name) for name in
                               ("eval_data.py", "eval_score.py", "eval_run.py"))}}


def collect(args, cfg, prepared, metadata, alias, path, output):
    limits = cfg["limits"][args.family]
    start = time.perf_counter()
    checkpoint = json.loads((path / "config.json").read_text())
    if checkpoint["model_type"] != {"s": "qwen2", "f": "olmo3"}[args.family]:
        raise ValueError(f"wrong tokenizer family: {path}")
    weights = sorted(path.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(path / "*.safetensors")
    print(f"{alias}: loading {path}", flush=True)
    model, info = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        device_map={"": args.device}, output_loading_info=True)
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(k):
            raise ValueError(f"non-strict load for {path}: {k}={info[k]}")
    model.eval()
    torch.cuda.synchronize()
    t_load = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    gc.collect()
    torch.cuda.empty_cache()
    timing = benchmark(model, cfg)
    collected = {}
    for task in cfg["tasks"]:
        begin = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        items = score_task(model, prepared[task], limits["logits_chunk"], args.fused)
        if args.limit is None and len(items) != metadata["data"][task]["items"]:
            raise ValueError(f"incomplete test run: {task}")
        file = output / f"{task}.jsonl"
        save(file, items, lines=True)
        elapsed = time.perf_counter() - begin
        collected[task] = {"items": len(items), "sha256": sha256(file),
                           "seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        print(f"{alias}: {task} collected {len(items)} items in {elapsed:.1f}s", flush=True)

    sources = {p: sha256(path / p) for p in
               ("config.json", "mapping.json", "fusion.json", "source.json") if (path / p).exists()}
    summary = {**metadata, "alias": alias, "model": str(path), "family": args.family,
               "source_hashes": sources, "tasks": collected, "speed": timing, "load_seconds": t_load,
               "num_parameters": sum(p.numel() for p in model.parameters()),
               "weight_bytes": sum(p.stat().st_size for p in weights),
               "checkpoint_bytes": sum(p.stat().st_size for p in path.iterdir() if p.is_file()),
               "gpu": torch.cuda.get_device_name(), "device": args.device,
               "seconds": time.perf_counter() - start,
               "torch": str(torch.__version__), "transformers": transformers.__version__,
               "python": platform.python_version()}
    save(output / "collected.json", summary)
    print(f"{alias}: completed and sealed in {summary['seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/eval.json"))
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path, default=Path("results/eval"))
    parser.add_argument("--family", choices=("s", "f"), required=True)
    parser.add_argument("--models", nargs="+", required=True, help="alias=checkpoint_path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--wait", type=int, default=0, help="Maximum seconds to wait per checkpoint")
    parser.add_argument("--flag", help="Readiness marker in checkpoint folder")
    parser.add_argument("--fused", action="store_true", help="Use flash-attn's Triton cross entropy")
    parser.add_argument("--limit", type=int, help="Partial checks in a separate smoke-test folder")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.limit is not None:
        args.output = args.output / "smoke"
        if args.limit < 1:
            raise ValueError("limit must be positive")
    torch.cuda.set_device(args.device)
    cfg = json.loads(args.config.read_text())
    family = args.family
    metadata = manifest(args, cfg, family)
    tokenizer = Tokenizer.from_file(cfg["tokenizer"][family])
    print("Encoding frozen prompts:", family, flush=True)
    inputs = {task: task_inputs(args.data, task, tokenizer, cfg, cfg["limits"][family], args.limit)
              for task in cfg["tasks"]}
    print("Prepared batches:", {k: len(v) for k, v in inputs.items()}, flush=True)
    for spec in args.models:
        alias, path = spec.split("=", 1)
        destination = args.output / family / alias
        ready = destination / "collected.json"
        if ready.exists() and not args.force:
            previous = json.loads(ready.read_text())
            if previous["model"] != path or any(previous[k] != v for k, v in metadata.items()):
                raise RuntimeError(f"stale run {destination}, use a new output folder")
            print("Already collected:", alias, flush=True)
            continue
        wait_for_files(Path(path), args.flag, time.monotonic() + args.wait)
        gc.collect()
        torch.cuda.empty_cache()
        collect(args, cfg, inputs, metadata, alias, Path(path), destination)


if __name__ == "__main__":
    main()
