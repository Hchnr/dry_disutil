"""Consume complete S/F exports from multiple independent GPU workers.

With PYTHONPATH=src, run once per GPU:
python scripts/eval_queue.py --device cuda:4 --groups s f --fused
The optional m3 group is separate and should only be added after its gate passes.
"""
import argparse
import fcntl
import gc
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.eval_run import collect, manifest, task_inputs


def targets(groups):
    if "s" in groups:
        yield "s", "qwen", Path("data/models/qwen"), "source.json"
    if "f" in groups:
        for name in ("olmo-base", "olmo-math", "olmo-code"):
            yield "f", name, Path("data/models") / name, "source.json"
        for name in ("mean", "allocate", "pair", "random", "math_ffn", "code_ffn",
                     "task", "ties", "tsv", "actmat"):
            yield "f", name, Path("artifacts/f") / name, "fusion.json"
    if "m3" in groups:
        for name in ("small_math", "small_code", "small_after", "small_joint"):
            yield "f", name, Path("artifacts/f") / name, "fusion.json"
    if "s" in groups:
        names = ["4096_weight_weight", "4096_norm", "4096_weight_delete", "4096_cal_cal32",
                 "4096_random", "4096_lila", "4096_fold"]
        names.extend(f"4096_{method}{n}" for n in (4, 32)
                     for method in ("weight_cal", "cal_weight", "cal_cal", "weight_ridge", "norm_ridge")
                     if not (n == 32 and method == "cal_cal"))
        names.extend(f"{size}_{method}" for size in (4480, 3328)
                     for method in ("weight_weight", "norm", "cal_cal32"))
        for name in names:
            yield "s", name, Path("artifacts/s") / name, "mapping.json"


def work(args, family, name, path, destination, cfg, cache):
    gc.collect()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    required = (28 if family == "f" else 17) * 2**30
    if free < required:
        raise MemoryError(f"{free/2**30:.1f} GiB free, need {required/2**30:.1f} GiB with headroom")
    args.family = family
    if family not in cache:
        meta = manifest(args, cfg, family)
        tokenizer = Tokenizer.from_file(cfg["tokenizer"][family])
        inputs = {task: task_inputs(args.data, task, tokenizer, cfg, cfg["limits"][family], None)
                  for task in cfg["tasks"]}
        cache[family] = inputs, meta
    inputs, meta = cache[family]
    collect(args, cfg, inputs, meta, name, path, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--groups", nargs="+", default=["s", "f"], choices=["s", "f", "m3"])
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path, default=Path("results/eval"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval.json"))
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--wait", type=int, default=6 * 3600, help="Maximum idle seconds")
    args = parser.parse_args()
    args.limit = None
    torch.cuda.set_device(args.device)
    cfg = json.loads(args.config.read_text())
    jobs = list(targets(args.groups))
    print(f"{args.device}: waiting for {len(jobs)} checkpoints", flush=True)
    last_work = time.monotonic()
    cache = {}
    while True:
        pending = []
        for family, name, path, marker in jobs:
            destination = args.output / family / name
            ready = destination / "collected.json"
            if ready.exists():
                continue
            pending.append(name)
            if not (path / marker).is_file():
                continue
            destination.mkdir(parents=True, exist_ok=True)
            with (destination / ".lock").open("a") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if ready.exists():
                    continue
                print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), "claimed", name, flush=True)
                try:
                    work(args, family, name, path, destination, cfg, cache)
                except MemoryError as e:
                    print(str(e), flush=True)
                    time.sleep(20)
                    continue
                gc.collect()
                torch.cuda.empty_cache()
                last_work = time.monotonic()
                break
        else:
            if not pending:
                print("Queue complete", flush=True)
                break
            if time.monotonic() - last_work > args.wait:
                raise TimeoutError(f"unavailable checkpoints: {pending}")
            time.sleep(5)


if __name__ == "__main__":
    main()
