"""Compare FlashAttention and two ragged layouts in attention-only CUDA graphs."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
from flash_attn import flash_attn_with_kvcache
from safetensors import safe_open

from drydistill.compact_cache import key_cache_indices
from drydistill.head_major_decode import head_major_attention, store_head_major_step
from drydistill.packed_attention_kernels import packed_decode, store_static_step
from drydistill.packed_decode import key_layout


def capture(call):
    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    return graph, output


def measure(graphs, iterations, rounds):
    timings = {name: [] for name in graphs}
    variants = list(graphs)
    for turn in range(rounds):
        for name in variants[turn % len(variants):] + variants[:turn % len(variants)]:
            graph, _ = graphs[name]
            graph.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                graph.replay()
            end.record()
            end.synchronize()
            timings[name].append(1000 * start.elapsed_time(end) / iterations)
    return timings


def benchmark(keep, capacity, batch, steps, rounds, variants, *, heads=32, width=128, check_boundary=False):
    live = keep.numel()
    layouts = key_layout(keep, heads, width)
    scale = width ** -0.5
    options = {"device": keep.device, "dtype": torch.bfloat16}
    full = torch.randn(batch, capacity, heads, width, **options)
    data = full.flatten(-2).index_select(-1, keep)
    full.zero_()
    full.flatten(-2).index_copy_(-1, keep, data)
    values = torch.randn_like(full)
    q = torch.randn(batch, 1, heads, width, **options)
    k, v = full[:, -1:].contiguous(), values[:, -1:].contiguous()
    packed_values = values.clone()
    key_t = data.transpose(1, 2).contiguous()
    value_t = values.permute(0, 2, 3, 1).contiguous()
    positions = torch.full((batch,), capacity - 1, device=keep.device, dtype=torch.int32)
    dense_indices = torch.arange(heads * width, device=keep.device)

    def flash():
        store_static_step(k, v, full.flatten(-2), values, dense_indices, positions)
        return flash_attn_with_kvcache(q, full, values, cache_seqlens=(positions + 1).clamp_max(capacity), softmax_scale=scale)

    def packed():
        store_static_step(k, v, data, packed_values, keep, positions)
        return packed_decode(
            q.transpose(1, 2), data[:, None], packed_values.transpose(1, 2),
            *layouts, scale, lengths=(positions + 1).clamp_max(capacity),
        ).transpose(1, 2)

    def transposed(block, warps):
        store_head_major_step(k, v, key_t, value_t, keep, positions)
        return head_major_attention(
            q, key_t, value_t, *layouts, positions, scale, block_t=block, warps=warps,
        )

    graphs = {"flash": capture(flash), "packed": capture(packed)}
    for block, warps in variants:
        graphs[f"head_major_{block}x{warps}"] = capture(lambda: transposed(block, warps))
    timings = measure(graphs, steps, rounds)
    locations = [positions.clone()]
    if check_boundary:
        locations.extend((positions + 1, positions.abs() % 2, positions // 2))
        if batch > 1:
            locations[1][0] = capacity + 3
            locations[1][1] = 63
    error = {}
    for location in locations:
        positions.copy_(location)
        for graph, _ in graphs.values():
            graph.replay()
        expected = graphs["packed"][1].float()
        for name, (_, output) in graphs.items():
            torch.testing.assert_close(output.float(), expected, rtol=0.025, atol=0.007)
            error[name] = max(error.get(name, 0), (output.float() - expected).abs().max().item())
    total_values = heads * width
    return {
        "batch": batch, "capacity": capacity, "live_key_size": live,
        "key_head_widths": (layouts[0][1:] - layouts[0][:-1]).tolist(),
        "max_abs_error_vs_packed": error, "timings_us": timings,
        "median_us": {name: median(rows) for name, rows in timings.items()},
        "cache_bytes": {"flash": 4 * batch * capacity * total_values,
                        "packed": 2 * batch * capacity * (live + total_values),
                        "head_major": 2 * batch * capacity * (live + total_values)},
    }


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    torch.manual_seed(20261218)
    rows = []
    report = {"device": torch.cuda.get_device_name(), "candidate": str(args.checkpoint), "dtype": "bfloat16",
              "torch": torch.__version__, "triton": triton.__version__,
              "replays_per_round": args.steps, "rounds": args.rounds, "results": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with safe_open(args.checkpoint / "model.safetensors", framework="pt", device="cpu") as weights:
        for layer, capacity in args.cases:
            gain = weights.get_tensor(f"model.layers.{layer}.self_attn.k_norm.weight").view(32, 128)
            keep = key_cache_indices(gain == 0).to(args.device)
            for batch in args.batches:
                row = benchmark(keep, capacity, batch, args.steps, args.rounds, args.variants,
                                check_boundary=args.check_boundary)
                row["layer"] = layer
                rows.append(row)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(layer, capacity, batch, row["median_us"], row["max_abs_error_vs_packed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--cases", type=lambda s: tuple(map(int, s.split(":"))), nargs="+", default=[(0, 4096), (3, 8246)])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--variants", type=lambda s: tuple(map(int, s.split(":"))), nargs="+", default=[(128, 4)])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--check-boundary", action="store_true")
    run(parser.parse_args())
