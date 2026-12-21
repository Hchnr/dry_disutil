"""Measure direct dynamic-slot graph prefill on the frozen independent queues."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as benchmark
import bench_olmo3_slot_prefill_fusion as fusion
import numpy as np
import torch
from bench_olmo3_slot_prefill_matched_dense import DenseCacheAudit

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_prefill_graph import SlotPrefillGraph
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

ARMS = ("teacher_graph_a", "teacher_graph_b", "teacher_eager", "student_eager", "student_graph")
METRICS = ("prefill_ms", "decode_ms", "total_ms", "first_wave_ms", "tokens_per_second", "request_peak_extra_bytes")
REPORT = Path("reports/query_compact/olmo3_bounded_slot_projection")


def freeze(args, device):
    plan, catalog = bounded.ready(args)
    prior = REPORT / args.domain
    previous = json.loads((prior / "protocol.json").read_text())
    if plan["requests"] != previous["requests"] or plan["capacity"] != previous["capacity"]:
        raise ValueError("The graph benchmark requires the same qualified independent queue")
    args.output.mkdir(parents=True, exist_ok=False)
    selected = (Path(__file__), Path("src/drydistill/olmo3_slot_prefill_graph.py"), prior / "protocol.json",
                prior / "outcome.json", args.registry / "qualification.json", Path(bounded.__file__),
                Path(benchmark.__file__), Path(fusion.__file__))
    plan["sha256"] |= {str(path): sha256(path) for path in selected}
    plan["timing_orders"] = [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)]
    plan["scope"] += (" Capture one prefill CUDA graph per real full prompt shape, with a CUDA slot selector. "
                      "Both teacher and student get direct cache publication and the same graph treatment. "
                      "Prior fused/eager paths provide same-weight controls. Each teacher and student is "
                      "independently checked for full BF16 output and full valid cache parity.")
    plan["device"] = str(device)
    save(args.output / "protocol.json", plan)
    return plan, catalog


class Bank:
    def __init__(self, decoder, examples, scope):
        self.entries = {n: SlotPrefillGraph(decoder, ids, scope) for n, ids in sorted(examples.items())}
        self.usage = Counter()

    def __call__(self, ids, slot):
        n = ids.shape[1]
        self.usage[(n, slot)] += 1
        return self.entries[n](ids, slot)


@contextmanager
def captured_scope(runtime, dispatch=None):
    projection = patch.object(epilogue, "F", SimpleNamespace(linear=dispatch.linear)) if dispatch else nullcontext()
    with runtime.active(), projection:
        yield


def exact(reference, observed):
    result, baseline = reference
    rival, current = observed
    if result["output_ids"] != rival["output_ids"] or len(baseline) != len(current):
        raise ValueError("The graph changed actual delivery")
    count = 0
    for (key, a), (other, b) in zip(baseline, current, strict=True):
        if key != other or not benchmark.bitwise(a, b):
            raise ValueError(f"The graph changed a BF16 logit at {key}")
        count += b.numel()
    return count


def statistics(rows, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for key in METRICS:
        points = [{label: row["arms"][label][key] for label in ARMS} for row in rows]
        for row in points:
            row["teacher_graph"] = (row["teacher_graph_a"] + row["teacher_graph_b"]) / 2
        pairs = (("teacher_graph_a", "teacher_graph_b"), ("teacher_graph", "teacher_eager"),
                 ("student_graph", "student_eager"), ("student_graph", "teacher_graph"),
                 ("student_eager", "teacher_eager"))
        out[key] = {"median": {arm: median(row[arm] for row in points) for arm in points[0]},
                    "paired": {f"{a}_vs_{b}": benchmark.ratio_ci(
                        [100 * (row[a] / row[b] - 1) for row in points], rng)
                        for a, b in pairs if all(row[b] > 0 for row in points)}}
    return out


@torch.inference_mode()
def run(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    plan, catalog = freeze(args, device)
    requests = plan["requests"]
    inputs = [torch.tensor([row["prompt"]], device=device) for row in requests]
    examples = {x.shape[1]: x for x in reversed(inputs)}
    teacher = benchmark.load_checkpoint(benchmark.TEACHER, device)
    student = benchmark.load_checkpoint(benchmark.STUDENT, device)
    counts = [sum(p.numel() for p in m.parameters()) for m in (teacher, student)]
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("The fully qualified teacher/student did not load")
    with ExitStack() as live_rope:
        for model in (teacher, student):
            live_rope.enter_context(olmo_layer_rope(model))
        old = StaticDecoder(teacher, benchmark.BATCH, plan["capacity"], packed=False)
        small = fusion.SameDecode(student, benchmark.BATCH, plan["capacity"])
        services = {"teacher": benchmark.SlotService(old, benchmark.FlashPrefillLayer),
                    "student": benchmark.SlotService(small, _DirectPrefillLayer)}
        dense, thin = DenseOlmo3SlotPrefillRotary(teacher), epilogue.CompactOlmo3SlotPrefillRotary(student)
        services["student"].compact_prefill = thin
        dispatch, expected = bounded.attach(args, plan, catalog, services["student"])
        scopes = {"teacher": lambda: captured_scope(dense),
                  "student": lambda: captured_scope(thin, dispatch)}
        graph_setup, banks = {}, {}
        for role, decoder in (("teacher", old), ("student", small)):
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            before, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            banks[role] = Bank(decoder, examples, scopes[role])
            torch.cuda.synchronize(device)
            graph_setup[role] = {"graphs": len(examples), "seconds": perf_counter() - start,
                                 "resident_delta_bytes": torch.cuda.memory_allocated(device) - before,
                                 "reserved_delta_bytes": torch.cuda.memory_reserved(device) - reserved,
                                 "peak_increment_bytes": torch.cuda.max_memory_allocated(device) - before}
            save(args.output / "graph_setup.json", graph_setup)
            print(role, "prefill bank", graph_setup[role], flush=True)

        def measure(arm, *, memory=None, verify=False):
            role = arm.split("_", 1)[0]
            use_graph = "_graph" in arm
            service = services[role]
            eager_prefill = service.prefill
            if use_graph:
                service.prefill = banks[role]
            observer = None
            if memory is not None:
                audit = DenseCacheAudit if role == "teacher" else fusion.SlotCacheAudit
                observer = audit(service, requests, inputs, memory, verify=verify)
            torch.cuda.synchronize(device)
            before = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            before_dispatch = dispatch.used
            bank = banks[role]
            before_graph = sum(bank.usage.values())
            try:
                with (nullcontext() if use_graph else scopes[role](),
                      observer.active() if observer is not None else nullcontext()):
                    d = service.decoder
                    result, proof = benchmark.stream(service, requests, inputs, (d.graph, d.output),
                                                      audit=observer is not None)
            finally:
                service.prefill = eager_prefill
            calls = dispatch.used - before_dispatch
            graph_calls = sum(bank.usage.values()) - before_graph
            if calls != (expected if role == "student" and not use_graph else 0):
                raise ValueError("The live prefill left the exact registered projection route")
            if graph_calls != (len(requests) if use_graph else 0):
                raise ValueError("The live prefill left the fixed graph bank")
            result.update(graph_prefill_calls=graph_calls, eager_exact_projection_calls=calls,
                          request_peak_extra_bytes=torch.cuda.max_memory_allocated(device) - before,
                          resident_kv_bytes=service.decoder.cache_bytes())
            return result, proof, observer.counts if observer is not None else None

        witnesses, expected_ids = {}, {}
        for role in ("teacher", "student"):
            memory = {}
            baseline = measure(f"{role}_eager", memory=memory)
            graph = measure("teacher_graph_a" if role == "teacher" else "student_graph", memory=memory, verify=True)
            count = exact(baseline[:2], graph[:2])
            if memory or baseline[2] != graph[2]:
                raise ValueError("The graph did not audit the same complete effective cache")
            witnesses[role] = {"exact_logits": count, "exact_ids": graph[0]["delivered"], "cache": graph[2],
                               "slot_replays": {f"{n}:{slot}": count for (n, slot), count in banks[role].usage.items()}}
            expected_ids[role] = graph[0]["output_ids"]
            save(args.output / "parity.json", witnesses)
            print(role, "exact full-queue parity", count, graph[0]["delivered"], flush=True)

        rows = []
        for order in plan["timing_orders"]:
            arms = {}
            for arm in order:
                arms[arm], _, _ = measure(arm)
                if arms[arm]["output_ids"] != expected_ids[arm.split("_", 1)[0]]:
                    raise ValueError("A timed request changed actual generation")
            rows.append({"order": order, "arms": arms})
            save(args.output / "rounds.json", rows)
            print(len(rows), {name: round(x["total_ms"], 2) for name, x in arms.items()}, flush=True)
        save(args.output / "result.json", statistics(rows, plan.get("seed", 20261220)))
        save(args.output / "outcome.json", {"exact": True, "parameters": counts,
             "pins": {name: sha256(args.output / name) for name in (
                 "protocol.json", "graph_setup.json", "dispatch.json", "parity.json", "rounds.json", "result.json",
             )}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    run(parser.parse_args())
