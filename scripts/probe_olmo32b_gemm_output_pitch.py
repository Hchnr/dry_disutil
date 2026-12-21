"""Test a padded output stride without changing logical OLMo 32B projection dimensions."""

import argparse
import fcntl
import json
import os
from pathlib import Path
from statistics import median
import tempfile

from safetensors import safe_open
import torch
import torch.nn.functional as F


ROOT = Path("/tmp/dry_disutil_20261218/olmo32b/quartet_ffn_protection/vocab_branch_metric/context_metric_refit")
PACKAGE = ROOT / "rare_output_mass/anchored_logits/balanced_local_basis/spectral_partition"


def capture(func):
    side = torch.cuda.Stream()
    caller = torch.cuda.current_stream()
    side.wait_stream(caller)
    with torch.cuda.stream(side):
        func()
    caller.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        output = func()
    return graph, output


def time_graph(graph, replays=6):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


def kernel_events(call):
    with tempfile.TemporaryDirectory(prefix="olmo32b-gemm-pitch-") as tmp:
        path = Path(tmp) / "trace.json"
        with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA)) as trace:
            call()
            torch.cuda.synchronize()
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    return [{"name": row["name"], "grid": row["args"].get("grid"), "block": row["args"].get("block")}
            for row in events if row.get("cat") in {"kernel", "gpu_memset"}]


@torch.inference_mode()
def run(args):
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.manual_seed(80291)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    index = json.loads((PACKAGE / "model.safetensors.index.json").read_text())["weight_map"]
    plans = json.loads((PACKAGE / "overlay.json").read_text())["projections"]
    result = {"package": str(PACKAGE), "alignment": 128, "input": "fixed seeded synthetic BF16 with native shapes",
              "cuda": args.device, "cases": []}
    for b, length in ((1, 4608), (2, 1280)):
        x = torch.randn(b, length, 5120, dtype=torch.bfloat16, device=device)
        matrix = x.flatten(0, 1)
        for layer in args.layers:
            for role in ("q", "k"):
                key = f"model.layers.{layer}.self_attn.{role}_proj.weight"
                with safe_open(PACKAGE / index[key], framework="pt", device=str(device)) as shard:
                    weight = shard.get_tensor(key)
                if plans[role][layer].get("diagonal", False):
                    weight = weight[:-1]
                n = weight.shape[0]
                capacity = (n + 127) // 128 * 128
                padded = x.new_empty((len(matrix), capacity))[:, :n]
                baseline = capture(lambda: F.linear(x, weight))
                candidate = capture(lambda: torch.mm(matrix, weight.T, out=padded))
                baseline[0].replay()
                candidate[0].replay()
                a = baseline[1].flatten(0, 1)
                other = candidate[1]
                changed = int((a.view(torch.int16) != other.view(torch.int16)).sum())
                ms = [[], []]
                for turn in range(5):
                    for slot in (turn % 2, 1 - turn % 2):
                        ms[slot].append(time_graph((baseline, candidate)[slot][0]))
                row = {"batch": b, "prefix": length, "layer": layer + 1, "projection": role, "width": n,
                       "output_stride": other.stride(0), "elements": a.numel(), "changed_bits": changed,
                       "max_abs_difference": float((a.float() - other.float()).abs().max()),
                       "native_us": median(ms[0]), "pitched_us": median(ms[1]), "replays_us": ms}
                if args.trace:
                    row["kernel_dispatch"] = {"native": kernel_events(lambda: F.linear(x, weight)),
                                              "pitched": kernel_events(lambda: torch.mm(matrix, weight.T, out=padded))}
                result["cases"].append(row)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                print(b, length, layer + 1, role, n, changed, round(row["native_us"], 2),
                      round(row["pitched_us"], 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=5)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--layers", type=int, nargs="+", default=(0, 15, 32, 63))
    cli.add_argument("--trace", action="store_true")
    args = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
