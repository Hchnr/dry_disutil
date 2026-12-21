"""Alternate full and suffix calibration on the same GPU and verify each curve."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from drydistill.prefix_compress import EXTRA_MODELS
from drydistill.single_export import clock
from drydistill.single_probe import capture, inputs, load
from drydistill.width_search import make_curves


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    cfg = json.loads(Path("configs/single.json").read_text())
    cfg["models"].update({name: {"path": path} for name, path in EXTRA_MODELS.items()})
    rows = []
    for model, width, step, radius in [("qwen", 4096, 256, 2), ("smollm2-360m", 2176, 128, 3)]:
        net, tok = load(model, cfg, args.device)
        ids, _ = inputs(cfg, tok, "train", args.device)
        ids = ids[:4]
        layers = len(net.model.layers)
        teacher = capture(net, list(range(layers)), ids, 4)
        grid = [width + offset * step for offset in range(-radius, radius + 1)]
        options = [grid] * layers
        reference = None
        for repetition in range(args.repeats):
            for suffix in [False, True] if repetition % 2 == 0 else [True, False]:
                torch.cuda.reset_peak_memory_stats(args.device)
                t = clock(args.device)
                result = make_curves(net, ids, teacher, options, cfg["sequence_length"], suffix_replay=suffix)
                peak = torch.cuda.max_memory_allocated(args.device)
                elapsed = clock(args.device) - t
                curve = result[1]
                values = np.array([r[str(w)]["kl"] for r in curve for w in grid])
                if reference is None:
                    reference = values
                diff = abs(values - reference).max()
                nontrivial = sum(w < net.config.intermediate_size for w in grid)
                calls = layers + nontrivial * (layers * (layers + 1) // 2 if suffix else layers**2)
                row = {
                    "model": model,
                    "repetition": repetition,
                    "replay": "suffix" if suffix else "full",
                    "seconds": elapsed,
                    "peak_gpu_bytes": peak,
                    "calibration_decoder_layers": calls,
                    "max_absolute_kl_difference": diff,
                }
                rows.append(row)
                print(row, flush=True)
                del result
        del net
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("reports/width_search/suffix_timing.csv"))
    run(parser.parse_args())
