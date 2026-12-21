"""Compare resident dense and factored BF16 output heads on identical hidden states."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from drydistill.factored_output import FactoredOutput
from drydistill.single_probe import dump


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    with safe_open(args.anchor / "model.safetensors", framework="pt") as state:
        dense = state.get_tensor("lm_head.weight").to(device)
    with safe_open(args.student / "model.safetensors", framework="pt") as state:
        project = state.get_tensor("lm_head.project.weight").to(device)
        readout = state.get_tensor("lm_head.readout.weight").to(device)
    if dense.dtype != project.dtype or project.dtype != readout.dtype or dense.dtype != torch.bfloat16:
        raise ValueError("Benchmarked performances must use the same BF16 storage and compute")
    vocab, hidden = dense.shape
    model = FactoredOutput(hidden, vocab, project.shape[0], device=device, dtype=dense.dtype)
    model.project.weight.copy_(project)
    model.readout.weight.copy_(readout)
    del project, readout
    ops = (lambda values: F.linear(values, dense), model)
    seed = torch.Generator(device=device).manual_seed(20261218)
    observations = []
    with torch.cuda.device(device):
        for length in (1, 32, 512):
            x = torch.randn(length, hidden, generator=seed, device=device, dtype=dense.dtype)
            for _ in range(8):
                if any(op(x).shape != (length, vocab) for op in ops):
                    raise ValueError("Unexpected vocabulary dimensions")
            samples = []
            for pair in range(15):
                elapsed = [None, None]
                order = (0, 1) if pair % 2 == 0 else (1, 0)
                for arm in order:
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(5):
                        values = ops[arm](x)
                        del values
                    end.record()
                    end.synchronize()
                    elapsed[arm] = start.elapsed_time(end) / 5
                samples.append(elapsed)
            observations.append({"positions": length, "paired_ms": samples,
                                 "dense_median_ms": statistics.median(row[0] for row in samples),
                                 "factor_median_ms": statistics.median(row[1] for row in samples),
                                 "paired_speedup_median": statistics.median(a / b for a, b in samples)})
    receipt = json.loads((args.student / "mapping.json").read_text())
    dump(args.output, {"gpu": torch.cuda.get_device_name(device), "pytorch": torch.__version__, "rank": receipt["rank"],
                       "model_sha256": receipt["model_sha256"], "vocab": vocab, "hidden": hidden,
                       "scope": "Resident output head only, alternating CUDA timings, synthetic inputs after construction",
                       "samples": observations})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    run(parser.parse_args())
