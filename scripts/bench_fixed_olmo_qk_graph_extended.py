"""Repeat the fixed Q/K-only runtime comparison for longer text generation."""

import argparse
import json
import time
from pathlib import Path

import torch

import bench_fixed_olmo_qk_graph as brief
from drydistill.compact_projection_graph import CompactProjectionGraphs
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


STEPS = 128
LOCALES = ("en", "ja")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    short_request, old_inputs = brief.request, brief.original_inputs
    setup = {}

    def long_request(*args, **kwargs):
        return short_request(*args, **kwargs, steps=STEPS)

    def fixed_inputs(*args, **kwargs):
        prompts = old_inputs(*args, **kwargs)
        return [record for record in prompts if record["locale"] in LOCALES]

    class RecordedProjectionGraphs(CompactProjectionGraphs):
        def __init__(self, model):
            device = model.device
            torch.cuda.synchronize(device)
            a, r = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            super().__init__(model)
            torch.cuda.synchronize(device)
            setup.update({
                "first_capture_wall_ms": 1000 * (time.perf_counter() - start),
                "incremental_allocated_bytes": torch.cuda.memory_allocated(device) - a,
                "incremental_reserved_bytes": torch.cuda.memory_reserved(device) - r,
                "peak_incremental_allocated_bytes": torch.cuda.max_memory_allocated(device) - a,
            })

    brief.request = long_request
    brief.original_inputs = fixed_inputs
    brief.CompactProjectionGraphs = RecordedProjectionGraphs
    try:
        brief.run(args.device, args.output)
    finally:
        if args.output.exists():
            result = json.loads(args.output.read_text())
            dump(args.output, result | {"requested_locales": LOCALES, "steady_steps": STEPS, "capture_setup": setup,
                                       "extension_sha256": file_hash(Path(__file__))})
