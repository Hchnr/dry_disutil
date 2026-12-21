"""Summarize a real decode trace without attributing GPU idle time from kernel names."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


GPU_ACTIVITY = {"kernel", "gpu_memcpy", "gpu_memset"}
CPU_CUDA = {"cuda_driver", "cuda_runtime"}


def interval(event):
    start = event["ts"]
    return start, start + event["dur"]


def union_us(intervals):
    total = 0.0
    open_start = open_end = None
    for start, end in sorted(intervals):
        if open_start is None:
            open_start, open_end = start, end
        elif start <= open_end:
            open_end = max(open_end, end)
        else:
            total += open_end - open_start
            open_start, open_end = start, end
    return total if open_start is None else total + open_end - open_start


def fraction_inside(begin, end, event):
    start, stop = interval(event)
    clipped = max(begin, start), min(end, stop)
    return clipped if clipped[0] < clipped[1] else None


def groups_us(events, begin, end, grouping):
    by_group = defaultdict(list)
    for event in events:
        clipped = fraction_inside(begin, end, event)
        if clipped:
            by_group[grouping(event)].append(clipped)
    return {key: {"count": len(parts), "union_us": union_us(parts),
                  "sum_us": sum(end - start for start, end in parts)}
            for key, parts in by_group.items()}


def role(name):
    return name.rsplit("/", 1)[-1]


def summarize(path):
    with gzip.open(path, "rt") as raw:
        raw = json.load(raw)
    events = [e for e in raw["traceEvents"] if e.get("ph") == "X" and all(k in e for k in ("ts", "dur"))]
    gpu = [e for e in events if e.get("cat") in GPU_ACTIVITY]
    copies = [e for e in gpu if e["cat"] == "gpu_memcpy"]
    cuda = [e for e in events if e.get("cat") in CPU_CUDA]
    annotations = [e for e in events if e.get("cat") == "user_annotation"]
    steps = sorted((e for e in annotations if e["name"].startswith("token_step/")), key=lambda e: e["ts"])
    if len(steps) != 3:
        raise ValueError("Expected three actual traced decode tokens")
    rows = []
    for mark in steps:
        begin, end = interval(mark)
        inside = sorted((e for e in annotations if e["name"].startswith("decode/") and begin <= e["ts"] < end),
                        key=lambda e: e["ts"])
        if Counter(role(e["name"]) for e in inside) != {"ffn": 64, "attn": 64, "embedding": 1, "readout": 1}:
            raise ValueError("Incomplete module markers")
        starts = [e["ts"] for e in inside]
        roles = {}
        graph_correlations = set()
        for e in cuda:
            index = bisect_right(starts, e["ts"]) - 1
            if not (begin <= e["ts"] < end and "correlation" in e.get("args", {}) and index >= 0):
                continue
            correlation = e["args"]["correlation"]
            if e["name"] == "cudaGraphLaunch":
                graph_correlations.add(correlation)
            span = inside[index]
            if e["ts"] <= span["ts"] + span["dur"]:
                roles[correlation] = role(span["name"])
        attributed = lambda e: roles.get(e["args"].get("correlation"), "outside_module_or_unattributed")
        memcpy = defaultdict(lambda: {"bytes": 0, "count": 0})
        peer_sizes = Counter()
        kernel_elapsed = Counter()
        graph_families = defaultdict(lambda: {"count": 0, "sum_us": 0.0})
        waited = []
        occupied = []
        for e in gpu:
            clipped = fraction_inside(begin, end, e)
            if not clipped:
                continue
            start, stop = clipped
            occupied.append(clipped)
            if e["cat"] == "gpu_memcpy":
                metric = memcpy[e["name"]]
                metric["bytes"] += e["args"]["bytes"]
                metric["count"] += 1
                if e["name"].startswith("Memcpy PtoP"):
                    src, dst, size = (e["args"][key] for key in ("fromDevice", "toDevice", "bytes"))
                    peer_sizes[(src, dst, size)] += 1
            elif e["cat"] == "kernel":
                kernel_elapsed[(attributed(e), e["name"])] += stop - start
                if e["args"].get("correlation") in graph_correlations:
                    family = e["name"].split("<", 1)[0]
                    graph_families[family]["count"] += 1
                    graph_families[family]["sum_us"] += stop - start
        for e in cuda:
            clipped = fraction_inside(begin, end, e)
            if clipped and "Synchronize" in e["name"]:
                waited.append(clipped)
        waiting_and_occupied = [(max(a, c), min(b, d)) for a, b in waited for c, d in occupied if max(a, c) < min(b, d)]
        rows.append({"step": int(role(mark["name"])), "trace_wall_us": end - begin,
                     "any_gpu_active_us": union_us(occupied), "both_gpus_inactive_us": (end - begin) - union_us(occupied),
                     "cuda_wait_cpu_union_us": union_us(waited),
                     "cuda_wait_cpu_overlapping_any_gpu_us": union_us(waiting_and_occupied),
                     "gpu_by_device": groups_us(gpu, begin, end, lambda e: str(e["args"].get("device", e["pid"]))),
                     "gpu_by_activity": groups_us(gpu, begin, end, lambda e: e["cat"]),
                     "gpu_copy_time_by_direction": groups_us(copies, begin, end, lambda e: e["name"]),
                     "gpu_by_launch_role": groups_us(gpu, begin, end, attributed),
                     "cpu_by_module": groups_us(inside, begin, end, lambda e: role(e["name"])),
                     "cpu_cuda_api_by_name": groups_us(cuda, begin, end, lambda e: e["name"]),
                     "memcpy_by_direction": dict(memcpy),
                     "peer_copy_sizes": [{"from": src, "to": dst, "bytes": size, "count": count}
                                         for (src, dst, size), count in sorted(peer_sizes.items())],
                     "qk_graph_kernels": {"launches": len(graph_correlations),
                                          "kernels": sum(v["count"] for v in graph_families.values()),
                                          "sum_us": sum(v["sum_us"] for v in graph_families.values()),
                                          "by_family": dict(graph_families)},
                     "largest_gpu_kernels": [{"role": r, "kernel": k, "sum_us": t}
                                              for (r, k), t in kernel_elapsed.most_common(18)]})
    return {"units": "microseconds unless named otherwise", "trace_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "scope": "Profiler-instrumented timings are separate from uninstrumented A/A and replays."
                     " Correlation maps launched GPU activities to module CPU ranges."
                     " Busy duration is a time union across the two GPUs, not a sum of streams."
                     " GPU inactivity is a gap bound and does not by itself prove CPU contention.",
            "median_wall_us": median(r["trace_wall_us"] for r in rows),
            "median_any_gpu_active_us": median(r["any_gpu_active_us"] for r in rows),
            "rows": rows}

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(summarize(args.trace), indent=2) + "\n")
