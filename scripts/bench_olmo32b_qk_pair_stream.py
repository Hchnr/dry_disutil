"""Measure paired Q/K decode replay on the validated three-device 32B checkpoints."""

import argparse
import fcntl
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median
from time import monotonic

import bench_olmo32b_quartet_resident as resident
import export_olmo32b_quartet_standalone as release
import torch
from bench_olmo_bpe_native import gpu_snapshot

from drydistill.compact_projection_pair_graph import CompactQKPairGraphs
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

REPORT = resident.REPORT / "qk_pair_stream"
ROLES = ("teacher_a", "teacher_b", "student_native", "student_qk_graph")
PROFILE_DECODE_STEPS = 4


def freeze(devices):
    old_lock = resident.REPORT / "protocol.json"
    baseline = json.loads(old_lock.read_text())
    previous = json.loads((resident.REPORT / "result.json").read_text())
    if (baseline["placement"] != [str(device) for device in devices]
            or baseline["split_after_layer"] != list(resident.SPLIT)
            or baseline["standalone_sha256"] != sha256(release.DEFAULT_PACKAGE / "standalone.json")
            or previous["protocol_sha256"] != sha256(old_lock) or len(previous["complete_cases"]) != 2):
        raise ValueError("The resident placements and qualified baseline must match the original comparison")
    requests = {request["name"]: request for request in baseline["requests"]}
    plan = {
        "previous_protocol_sha256": sha256(old_lock),
        "previous_result_sha256": sha256(resident.REPORT / "result.json"),
        "placements": [str(device) for device in devices],
        "split_after_layer": list(resident.SPLIT),
        "actual_delivered_steps": resident.STEPS,
        "roles": ROLES,
        "measured_orders": [[ROLES[index] for index in order] for order in resident.ORDERS] * 3,
        "teacher_AA_bound_pct": 5,
        "teacher_latency_upper_pct": 5,
        "resamples": 10_000,
        "seed": 20261220,
        "deterministic_cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "requests": [requests[name] for name in ("c4_b2_1280", "pg19_b1_4608")],
        "implementation": "Capture one original Q/K pair per layer and batch on the weight's device. "
                          "The original multistep prefix, attention, dynamic KV cache and host ID sequence stay in use. "
                          "Require bitwise logits/valid KV and each actual host ID before timing.",
        "profiling": "Separate instrumented request, one prefill and four single-token native steps per role. "
                     "Timing events are recorded on each resident layer device; sums cover module regions, "
                     "not estimated pure kernel time. The profile is separate from timed rounds.",
        "hashes": {str(path): sha256(path) for path in (Path(__file__), Path(resident.__file__),
                   Path("src/drydistill/compact_projection_pair_graph.py"),
                   Path("src/drydistill/query_compact.py"), Path("src/drydistill/olmo_rope.py"))},
    }
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists():
        raise FileExistsError(lock)
    save(lock, plan)
    return plan


def qualify_graphs(model, batch, devices):
    before = resident.resident(devices)
    started = monotonic()
    graphs = CompactQKPairGraphs(model, batch)
    resident.synchronize(devices)
    elapsed = (monotonic() - started) * 1000
    memory = [b - a for a, b in zip(before, resident.resident(devices), strict=True)]
    generators = {device: torch.Generator(device=device).manual_seed(20261220) for device in devices}
    counts = Counter()
    elements = 0
    for pair in graphs.pairs:
        replay = pair.replays[0]
        device = replay.buffer.device
        hidden = torch.randn(replay.buffer.shape, device=device, dtype=replay.buffer.dtype,
                             generator=generators[device])
        native = tuple(forward(hidden) for forward in replay.forwards)
        for left, right in zip(native, replay.run(hidden), strict=True):
            if not left.view(torch.uint8).equal(right.view(torch.uint8)):
                raise ValueError(f"Out-of-capture Q/K projection differs on {device}")
            elements += left.numel()
        counts[str(device)] += 1
    return graphs, {"graphs_by_device": dict(counts), "capture_wall_ms": elapsed,
                    "graph_live_extra_bytes_by_device": memory, "local_bitwise_values": elements}


def profile_regions(model, prompt, devices):
    groups = defaultdict(list)
    for layer in model.model.layers:
        for module in (layer.self_attn.q_proj, layer.self_attn.k_proj):
            groups["qk"].append(module)
        groups["attention"].append(layer.self_attn)
        groups["ffn"].append(layer.mlp)
    groups["head"].append(model.lm_head)
    with ExitStack() as hooks:
        regions = defaultdict(list)
        for name, modules in groups.items():
            for mod in modules:
                device = next(mod.parameters()).device
                starts = []

                def start(_module, _args, device=device, starts=starts):
                    mark = torch.cuda.Event(enable_timing=True)
                    mark.record(torch.cuda.current_stream(device))
                    starts.append(mark)

                def finish(_module, _args, _output, device=device, name=name, starts=starts):
                    mark = torch.cuda.Event(enable_timing=True)
                    mark.record(torch.cuda.current_stream(device))
                    regions[(name, str(device))].append((starts.pop(), mark))

                hooks.callback(mod.register_forward_pre_hook(start).remove)
                hooks.callback(mod.register_forward_hook(finish).remove)
        state = None
        tokens = prompt
        rows = []
        for _ in range(1 + PROFILE_DECODE_STEPS):
            regions.clear()
            resident.synchronize(devices)
            began = monotonic()
            state = model(input_ids=tokens, past_key_values=None if state is None else state.past_key_values,
                          use_cache=True, logits_to_keep=1)
            tokens = state.logits[:, -1].argmax(-1, keepdim=True)
            delivered = tokens.flatten().tolist()
            wall_ms = 1000 * (monotonic() - began)
            aggregate = defaultdict(dict)
            for (group, device), marks in regions.items():
                aggregate[group][device] = sum(a.elapsed_time(b) for a, b in marks)
            rows.append({"module_spans_ms": dict(aggregate), "instrumented_wall_ms": wall_ms, "ids": delivered})
    return rows


def summarize(plan, rows):
    adapted = [{"results": {"teacher_a": row["results"]["teacher_a"],
                            "teacher_b": row["results"]["teacher_b"],
                            "native_quartet": row["results"]["student_native"],
                            "cached_diagonal": row["results"]["student_qk_graph"]}} for row in rows]
    anchor = resident.summarize(plan, {"case": adapted})["case"]
    for values in anchor.values():
        values["student_native"] = values.pop("native_quartet")
        values["student_qk_graph"] = values.pop("cached_diagonal")
        values["graph_vs_same_weight_native"] = values.pop("cached_vs_same_weight_native")
    return anchor


@torch.inference_mode()
def run(devices):
    plan = freeze(devices)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    free = [torch.cuda.mem_get_info(device)[0] for device in devices]
    if any(size < 43 * 2**30 for size in free):
        raise ValueError(f"Insufficient memory for the matched fully resident model placements: {free}")
    start = resident.resident(devices)
    teacher = resident.allocate(release.SOURCE, devices)
    after_teacher = resident.resident(devices)
    student = resident.allocate(release.DEFAULT_PACKAGE, devices, compact=True)
    after_student = resident.resident(devices)
    memory = {
        "gpu_free_before_load": free,
        "teacher_allocated": [b - a for a, b in zip(start, after_teacher, strict=True)],
        "student_allocated": [b - a for a, b in zip(after_teacher, after_student, strict=True)],
        "devices": [gpu_snapshot(device) for device in devices],
    }
    save(REPORT / "memory.json", memory)
    results = {}
    with olmo_layer_rope(teacher), olmo_layer_rope(student):
        for request in plan["requests"]:
            name = request["name"]
            prompt = torch.tensor(request["ids"], device=devices[0], dtype=torch.long)
            graphs, setup = qualify_graphs(student, prompt.shape[0], devices)
            native = resident.stream(student, prompt, devices, audit=True)
            calls_before = graphs.replays
            with graphs.active():
                optimized = resident.stream(student, prompt, devices, audit=True)
            exact = resident.check_exact(native, optimized)
            exact["qk_graph"] = exact.pop("cached")
            exact["graph_replays"] = graphs.replays - calls_before
            if exact["graph_replays"] != (resident.STEPS - 1) * len(student.model.layers):
                raise ValueError("Expected one paired graph replay per layer and single-token decode step")
            expected_ids = exact["native"]["delivered"]
            del native, optimized
            save(REPORT / f"{name}_exactness.json", {"capture": setup, "full_request": exact})
            print("32B replay verified", name, exact["bitwise_logits"], exact["graph_replays"], flush=True)
            profiles = {}
            for arm in ("teacher_a", "student_native", "student_qk_graph"):
                with graphs.active() if arm == "student_qk_graph" else nullcontext():
                    profiles[arm] = profile_regions(teacher if arm == "teacher_a" else student, prompt, devices)
            save(REPORT / f"{name}_regions.json", profiles)
            print("32B replay profile", name, {arm: median(sum(row["module_spans_ms"]["qk"].values())
                  for row in trace[1:]) for arm, trace in profiles.items()}, flush=True)
            rows = []
            for i, order in enumerate([list(ROLES), list(reversed(ROLES)), *plan["measured_orders"]]):
                record = {}
                for arm in order:
                    with graphs.active() if arm == "student_qk_graph" else nullcontext():
                        model = teacher if arm.startswith("teacher_") else student
                        record[arm], _ = resident.stream(model, prompt, devices)
                if record["teacher_a"]["delivered"] != record["teacher_b"]["delivered"] or any(
                        record[arm]["delivered"] != expected_ids for arm in ROLES[2:]):
                    raise ValueError("A timed request lost its canonical generation trace")
                if i >= 2:
                    rows.append({"order": order, "results": record})
                    save(REPORT / f"{name}_rounds.json", rows)
                    print("32B replay round", name, len(rows), flush=True)
            results[name] = summarize(plan, rows)
            save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "cases": results})
            del graphs
            resident.synchronize(devices)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=3, type=int, default=(0, 2, 6))
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 for exact eager/replay comparison")
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lease = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{index}") for index in args.devices])
