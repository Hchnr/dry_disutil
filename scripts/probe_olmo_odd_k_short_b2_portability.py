"""Check the registered odd-K arithmetic at half the previous flattened prefill width."""

import argparse
import fcntl
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_odd_k_shared_request as shared
import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

ROOT = shared.ROOT.parent / "short_b2_portability"
LOCK = ROOT / "protocol.json"
SCRATCH = Path("/tmp/dry_disutil_20261218/olmo_odd_k_segments/short_b2_portability")
CUDA = Path("/usr/local/cuda/bin/nvcc")
CUTLASS = Path("/usr/local/lib/python3.12/dist-packages/nvidia/mathdx/external/cutlass/include")
ORIGINAL = SCRATCH.parent / "segment_replay.so"
SHAPE = (2, 640, 4096)
RACE_LAYERS = (0, 15, 31)
N_REPLAYS = 8
FAMILY = shared.all_layers.MATCH


def build():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    from_source = shared.bench.SOURCE.read_text()
    native_rows = "workspace, 2560, width, parts, stream"
    if from_source.count(native_rows) != 2:
        raise ValueError("The existing CUTLASS source no longer has both frozen row counts")
    source = from_source.replace(native_rows, f"workspace, {SHAPE[0] * SHAPE[1]}, width, parts, stream")
    derivative = SCRATCH / "segment_1280_rows.cu"
    binary = derivative.with_suffix(".so")
    argv = [str(CUDA), "-shared", "-Xcompiler=-fPIC", "-O3", "--expt-relaxed-constexpr", "-arch=sm_90",
            f"-I{CUTLASS}", str(derivative), "-o", str(binary)]
    if derivative.exists() and derivative.read_text() != source:
        raise ValueError("The previous short compiled source differs from the single row-count substitution")
    derivative.write_text(source)
    if not binary.exists():
        with (SCRATCH / "compile.log").open("w") as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
    return derivative, binary, argv


def freeze(derivative, binary, argv):
    source = shared.freeze(ORIGINAL)
    files = (Path(__file__), shared.LOCK, shared.bench.SOURCE, derivative, binary)
    plan = {"sources": source["sources"] | {str(p): sha256(p) for p in files}, "compile_argv": argv,
            "shape": list(SHAPE), "source_requests": source["cases"], "models": source["models"],
            "frozen_long_plan": source["layer_plan"], "device": 6, "race_layers_zero_based": list(RACE_LAYERS),
            "concurrent_graph_replays_per_stream": N_REPLAYS,
            "scope": "Reuse the two archived real text pairs at the new 640-token prefix length. For all 15 "
                     "previously registered odd widths, directly observe the native warmed CUDA grid at this "
                     "shape. Use the unmodified kernel logic compiled for the smaller leading row count and "
                     "the short native grid only when the original kernel family is observed. Compare retained, "
                     "rank-tail and normalized BF16 bits on both text batches. Separately test direct reuse of "
                     "the long tile and partition count. For the three fixed layers, test two independently "
                     "captured private pools on actual concurrent device streams, or report ineligibility. "
                     "Shared activity is permitted for these exactness and dispatch observations. No speed claim."}
    if LOCK.exists():
        if json.loads(LOCK.read_text()) != plan:
            raise ValueError("The short-shape portability protocol has changed")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        save(LOCK, plan)
    return plan


def short_dispatch(hidden, weight):
    native = shared.bench.boundary.profile(hidden, weight, SCRATCH)
    detected = [(x, FAMILY.search(x["name"])) for x in native]
    detected = [(x, m) for x, m in detected if m is not None]
    if len(detected) != 1:
        return {"native": native, "short_spec": None}
    node, match = detected[0]
    return {"native": native, "short_spec": [weight.shape[0], node["args"]["grid"][2], int(match.group(1))]}


def race(engine, weight, spec, inputs):
    device = weight.device
    captured = [shared.decode.capture(lambda x=x: engine(x, weight, spec), device) for x in inputs]
    reference = [F.linear(x, weight) for x in inputs]
    streams = [torch.cuda.Stream(device=device) for _ in inputs]
    caller = torch.cuda.current_stream(device)
    for stream in streams:
        stream.wait_stream(caller)
    with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA)) as trace:
        for _ in range(N_REPLAYS):
            for stream, (graph, _) in zip(streams, captured, strict=True):
                with torch.cuda.stream(stream):
                    graph.replay()
        torch.cuda.synchronize(device)
    trace_path = SCRATCH / "concurrent_replay.json"
    trace.export_chrome_trace(str(trace_path))
    events = [e for e in json.loads(trace_path.read_text())["traceEvents"]
              if e.get("cat") == "kernel" and FAMILY.search(e["name"])]
    # The derivative may retain a different demangled name from the native library.
    if not events:
        events = [e for e in json.loads(trace_path.read_text())["traceEvents"]
                  if e.get("cat") == "kernel" and "cutlass" in e["name"].lower()]
    observed_streams = sorted({e["tid"] for e in events})
    overlap = sum(max(0., min(a["ts"] + a["dur"], b["ts"] + b["dur"]) - max(a["ts"], b["ts"]))
                  for a in events for b in events if a["tid"] < b["tid"])
    graphs, output = zip(*captured, strict=True)
    return {"activation_difference_bits": shared.matched.bitwise(*inputs),
            "distinct_graph_pools": graphs[0].pool() != graphs[1].pool(),
            "distinct_outputs": output[0].data_ptr() != output[1].data_ptr(),
            "observed_cuda_streams": observed_streams, "projection_kernel_count": len(events),
            "projection_overlap_us": overlap,
            "replay_different_bits": [shared.matched.bitwise(x, y) for x, y in zip(output, reference, strict=True)]}


@torch.inference_mode()
def run(plan, binary):
    dev = plan["device"]
    with Path(f"/tmp/dry_disutil_20261218/cuda{dev}.lease").open("r+") as lock, \
            patch.object(shared.long.old, "GPU", dev), patch.object(shared.bench, "SHAPE", SHAPE):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_path = ROOT / "result.json"
        if record_path.exists():
            raise FileExistsError(record_path)
        snapshot = shared.long.old.snapshot()
        if snapshot["name"] != "NVIDIA H100 80GB HBM3" or snapshot["memory.free"] < 23 * 1024:
            raise RuntimeError(f"The H100 lacks available memory for the one-arm proof: {snapshot}")
        device = torch.device(f"cuda:{dev}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        role = shared.long.old.ROLES[1]
        student = shared.long.current.Weight(role, plan["models"][role], device)
        engine = shared.bench.SegmentReplay(binary)
        long_specs = {int(i): tuple(s) for i, s in plan["frozen_long_plan"].items()}
        record = {"protocol_sha256": sha256(LOCK), "device_before": snapshot, "dispatch": {},
                  "real_projection_proof": {}, "concurrent_replay": {}}
        states = {}
        with olmo_layer_rope(student.model), shared.decode.use_signed_rotary_restore():
            student.install(True)
            runtime = shared.bench.REFERENCE(student.model)
            for name, case in plan["source_requests"].items():
                ids = [row["ids"][:SHAPE[1]] for row in case["requests"]]
                cpu = torch.tensor(ids, dtype=torch.long).pin_memory()
                with patch.object(shared.bench, "LAYER_PLAN", long_specs):
                    states[name] = shared.bench.real_states(student, runtime, cpu)
            for i, spec in long_specs.items():
                pair = runtime.pairs[i]
                weight = pair.weights[1]
                expect = short_dispatch(states["c4"][i], weight)
                new = expect["short_spec"]
                record["dispatch"][i + 1] = expect | {"long_spec": spec, "same_plan": tuple(new or ()) == spec}
                if new is not None:
                    proof = {}
                    for name, inputs in states.items():
                        hidden = inputs[i]
                        adapted = shared.bench.local_check(engine, pair, hidden, tuple(new))
                        old = adapted if tuple(new) == spec else shared.bench.local_check(engine, pair, hidden, spec)
                        proof[name] = {"new_dispatch": adapted, "reuse_old_schedule": old}
                    record["real_projection_proof"][i + 1] = proof
                    print("layer", i + 1, "long", spec, "short", new,
                          {k: x["new_dispatch"]["raw_kept_different_bits"] for k, x in proof.items()}, flush=True)
                save(record_path, record)
            for i in RACE_LAYERS:
                profile = record["dispatch"][i + 1]["short_spec"]
                if profile is None:
                    continue
                outputs = record["real_projection_proof"][i + 1].values()
                if any(x["new_dispatch"]["raw_kept_different_bits"] or x["new_dispatch"]["raw_tail_different_bits"]
                       for x in outputs):
                    continue
                record["concurrent_replay"][i + 1] = race(engine, runtime.pairs[i].weights[1], tuple(profile),
                                                           [contexts[i] for contexts in states.values()])
                save(record_path, record)
        record["device_after"] = shared.long.old.snapshot()
        save(record_path, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    derivative, binary, argv = build()
    plan = freeze(derivative, binary, argv)
    print("short portability protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, binary)
