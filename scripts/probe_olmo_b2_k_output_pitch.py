"""Test aligned K output storage without changing the logical odd-width GEMM."""

import argparse
import fcntl
from pathlib import Path
from statistics import median
from unittest.mock import patch

import audit_olmo_b2_long_qk_dispatch as dispatch
import confirm_olmo_b2_shared_pad64_fresh as fresh
import probe_olmo_b2_k_output_padding as padding
import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_pitched_k import (
    ALIGNMENT,
    CompactOlmo3PitchedKPrefillPairs,
    normalized_from_thin,
    pitch_for,
    pitched_mm,
)
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

old = fresh.old
ROOT = fresh.ROOT / "exact_k_output_pitch"
LOCK = ROOT / "protocol.json"
ROLES = ("linear", "tight_out", "pitch64_out")
LAYERS = (0, 15, 31)


def freeze():
    parent = fresh.freeze()
    files = (Path(__file__), Path("src/drydistill/olmo3_b2_pitched_k.py"), fresh.LOCK,
             padding.LOCK, padding.ROOT / "result.json",
             Path("/opt/pytorch/pytorch/aten/src/ATen/native/cuda/Blas.cpp"))
    plan = {"sources": {str(p): sha256(p) for p in files}, "cases": parent["cases"], "models": parent["models"],
            "layers": list(LAYERS), "roles": list(ROLES), "pitch": ALIGNMENT, "paired_repeats": 16,
            "inner_replays": 8, "required_input_layer_median_speedup": 0.05,
            "scope": "Keep B2x1280, original weights and their logical odd output size including eight repair "
                     "rows. Only change mm.out destination stride to 64 alignment in one reusable arena. "
                     "Compare stock F.linear and a native-width contiguous torch.mm.out API control. "
                     "Measure every logical coordinate, original Q/K restore and RMS, CUDA dispatch, "
                     "padding-write sentinel and captured timing. Require exact parity in all six layer "
                     "states and at least 5% faster per-state relative to stock before whole-model "
                     "integration. Shared-load timings are isolated diagnostics only."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and old.prior.read(LOCK) != plan:
        raise ValueError("Output pitch probe changed")
    if not LOCK.exists():
        save(LOCK, plan)
    return plan


def capture(fn, device):
    caller = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    caller.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y = fn()
    graph.replay()
    torch.cuda.synchronize(device)
    return graph, y


def kernel_trace(fn, device):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True) as p:
        fn()
        torch.cuda.synchronize(device)
    return {"cuda": [{"name": e.name, "kernel_us": e.device_time_total}
                     for e in p.events() if str(e.device_type).endswith("CUDA")],
            "aten": [e.name for e in p.events() if e.name.startswith("aten::")]}


def benchmark(graphs, hidden, plan):
    results = []
    for i in range(plan["paired_repeats"]):
        rotation = i % len(ROLES)
        order = ROLES[rotation:] + ROLES[:rotation]
        if (i // len(ROLES)) % 2:
            order = order[::-1]
        row = {"order": list(order)}
        for name in order:
            start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(plan["inner_replays"]):
                graphs[name].replay()
            finish.record()
            finish.synchronize()
            row[name] = start.elapsed_time(finish) / plan["inner_replays"]
        results.append(row)
    return results


def probe_layer(hidden, native, trial, arena, plan):
    k = native.weights[1]
    shape_rows, width = hidden.shape[0] * hidden.shape[1], k.shape[0]
    pitch = pitch_for(width)
    if pitch <= width:
        raise ValueError("This experiment requires a genuine extra physical pitch")
    tight_storage = torch.empty((shape_rows * width,), dtype=hidden.dtype, device=hidden.device)
    sentinel = 1.875
    arena.fill_(sentinel)
    functions = {"linear": lambda: F.linear(hidden, k),
                 "tight_out": lambda: pitched_mm(hidden, k, tight_storage, width),
                 "pitch64_out": lambda: pitched_mm(hidden, k, arena, pitch)}
    raw_graphs, restored_graphs, evidence = {}, {}, {}
    raw_gold = F.linear(hidden, k)
    normalized_gold = native.normalized(hidden)
    for arm, operation in functions.items():
        graph, values = capture(operation, hidden.device)
        raw_graphs[arm] = graph
        pitch_evidence = {"shape": list(values.shape), "strides": list(values.stride()),
                          "same_arena_storage": values.data_ptr() == arena.data_ptr()}
        if arm == "pitch64_out":
            if values.data_ptr() != arena.data_ptr() or values.stride(-2) != pitch:
                raise ValueError("PyTorch changed or materialized the measured output destination")
            tail = arena[:shape_rows * pitch].view(shape_rows, pitch)[:, width:]
            pitch_evidence["guard_tail_untouched"] = bool((tail == sentinel).all())
        if arm == "linear":
            projection = lambda: native.normalized(hidden)
        elif arm == "pitch64_out":
            projection = lambda: trial.normalized(hidden)
        else:
            projection = lambda o=operation: normalized_from_thin(native, hidden, (F.linear(hidden, native.weights[0]), o()))
        norm_graph, normalized = capture(projection, hidden.device)
        restored_graphs[arm] = norm_graph
        evidence[arm] = {"layout": pitch_evidence, "stored_raw_k": dispatch.profile.bitwise(raw_gold, values),
                         "stored_raw_keep": dispatch.profile.bitwise(raw_gold[..., :native.active[1]],
                                                                    values[..., :native.active[1]]),
                         "stored_raw_repair": dispatch.profile.bitwise(raw_gold[..., native.active[1]:],
                                                                      values[..., native.active[1]:]),
                         "normalized_qk": [dispatch.profile.bitwise(a, b) for a, b in zip(normalized_gold, normalized, strict=True)],
                         "cuda_driver": kernel_trace(operation, hidden.device)}
    raw_time = benchmark(raw_graphs, hidden, plan)
    norm_time = benchmark(restored_graphs, hidden, plan)
    for key in ROLES:
        ev = evidence[key]
        ev["median_gemm_ms"] = median(row[key] for row in raw_time)
        ev["median_projection_and_restore_ms"] = median(row[key] for row in norm_time)
        ev["paired_relative_gemm"] = median(row[key] / row["linear"] - 1 for row in raw_time)
        ev["paired_relative_projection_and_restore"] = median(row[key] / row["linear"] - 1 for row in norm_time)
    gate = evidence["pitch64_out"]
    same = not gate["stored_raw_k"] and not any(gate["normalized_qk"]) and gate["layout"]["guard_tail_untouched"]
    faster = gate["paired_relative_projection_and_restore"] <= -plan["required_input_layer_median_speedup"]
    return {"arms": evidence, "raw_ms": raw_time, "projection_and_restore_ms": norm_time,
            "logical_k_width": width, "physical_k_pitch": pitch, "bitwise": same, "faster": faster}


@torch.inference_mode()
def run(plan, cohort, index):
    output = ROOT / f"{cohort}_gpu{index}.json"
    path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with path.open("r+") as lease, patch.object(old, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        gpu = old.snapshot()
        if gpu["name"] != "NVIDIA H100 80GB HBM3" or gpu["memory.free"] < 22 * 1024:
            raise RuntimeError("Expected a matching H100 with a 22 GiB capacity margin")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        role = old.ROLES[1]
        w = fresh.current.Weight(role, plan["models"][role], device)
        baseline = CompactOlmo3RMSScalarWritePairs(w.model)
        candidate = CompactOlmo3PitchedKPrefillPairs(w.model)
        cpu, _ = fresh.current.tensor_inputs(plan["cases"][cohort], 2, device)
        with olmo_layer_rope(w.model):
            states = dispatch.profile.hidden_states(dispatch.WeightScope(w, baseline), cpu)
        report = {"protocol_sha256": sha256(LOCK), "cohort": cohort, "gpu_before": gpu, "layers": [],
                  "parameters": sum(p.numel() for p in w.model.parameters()), "shared_k_arena_bytes": candidate.arena.nbytes}
        for i, h in states.items():
            result = probe_layer(h, baseline.pairs[i], candidate.pairs[i], candidate.arena, plan)
            report["layers"].append({"layer_one_based": i + 1, **result})
            save(output, report)
            print(cohort, i + 1, result["bitwise"], result["faster"],
                  {k: (v["stored_raw_k"], v["normalized_qk"], v["paired_relative_projection_and_restore"])
                   for k, v in result["arms"].items()}, flush=True)
        report["local_gate"] = all(r["bitwise"] and r["faster"] for r in report["layers"])
        report["gpu_after"] = old.snapshot()
        save(output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    cli.add_argument("--device", choices=(3, 5, 6), type=int, default=3)
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.cohort, args.device)
