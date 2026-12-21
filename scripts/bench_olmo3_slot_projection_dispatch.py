"""Qualify native-reduction-preserving forecasts on actual OLMo 3 compact projections."""

import argparse
import json
import re
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import bench_olmo3_ragged_slot_delivery as benchmark
import bench_olmo3_slot_prefill_fusion as fusion
import torch
import torch.nn.functional as F

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_projection_dispatch import (
    ProjectionPlan,
    SlotProjectionDispatch,
    SlotProjectionKernel,
)
from drydistill.olmo_rope import olmo_layer_rope

REPORT = Path("reports/query_compact/olmo3_ragged_slot_delivery")
DENSE_REPORT = Path("reports/query_compact/olmo3_slot_prefill_fusion")
NATIVE = re.compile(
    r"cutlass_(?:75|80)_tensorop_(bf16_)?s168(8|16)gemm_bf16_(128|256)x(128|256)(?:_64x3)?_tn_align[12]"
)
MAX_PARTS = 8
MIN_SPEEDUP = 0.05
SEED = 721089


def kernels_from_trace(path):
    events = json.loads(path.read_text())["traceEvents"]
    labels = {e["name"]: e for e in events if e.get("cat") == "user_annotation" and e["name"].startswith("slot_qk_")}
    matrices = [e for e in events if e.get("cat") == "cpu_op" and e["name"] == "aten::mm"]
    launched = {}
    for e in events:
        if e.get("cat") == "kernel":
            info = e.get("args", {})
            launched.setdefault(info.get("External id"), []).append({"name": e["name"], "grid": info.get("grid"),
                                                                      "block": info.get("block")})
    return {label: [kernel for m in matrices
                    if m["tid"] == marker["tid"] and marker["ts"] <= m["ts"] < marker["ts"] + marker["dur"]
                    for kernel in launched.get(m["args"].get("External id"), ())]
            for label, marker in labels.items()}


def collect(service, runtime, ids, names, *, profile=False):
    frames = {}

    def linear(hidden, weight):
        name = names[weight.data_ptr()]
        with torch.profiler.record_function(name) if profile else nullcontext():
            result = F.linear(hidden, weight)
        frames[name] = hidden, result
        return result

    with patch.object(epilogue, "F", SimpleNamespace(linear=linear)), runtime.active():
        if profile:
            with TemporaryDirectory(prefix="olmo3-qk-") as temp:
                with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA)) as trace:
                    service.prefill(ids, 0)
                    torch.cuda.synchronize(ids.device)
                path = Path(temp) / "trace.json"
                trace.export_chrome_trace(str(path))
                dispatch = kernels_from_trace(path)
        else:
            service.prefill(ids, 0)
            dispatch = {}
    if set(frames) != set(names.values()) or (profile and set(dispatch) != set(frames)):
        raise ValueError("Expected exactly one call to each of the 64 native projection sites")
    return frames, dispatch


def designs(launches):
    native = NATIVE.search(launches[0]["name"]) if launches else None
    if native is None or not launches[0]["grid"]:
        return []
    parts = launches[0]["grid"][2]
    if not 1 <= parts <= MAX_PARTS:
        return []
    serial, instruction, tile_m, tile_n = native.groups()
    if serial and len(launches) != 1:
        return []
    if not serial and (len(launches) != 2 or "splitKreduce" not in launches[1]["name"]):
        return []
    segment = ((4096 + 64 * parts - 1) // (64 * parts)) * 64
    wide_tile = (256, 128) if instruction == "8" else (128, 256)
    original_tile = (int(tile_m), int(tile_n))
    shapes = {(128, 128), original_tile} & {(128, 128), wide_tile}
    orders = ("serial_bf16",) if serial else ("fp32_forward", "bf16_parts")
    return [ProjectionPlan(parts, segment, m, n, int(instruction), order)
            for m, n in sorted(shapes) for order in orders]


def local_times(native, alternative):
    calls = native, alternative
    measured = [[], []]
    for i in range(5):
        for j in (i % 2, 1 - i % 2):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(4):
                calls[j]()
            stop.record()
            stop.synchronize()
            measured[j].append(250 * start.elapsed_time(stop))
    native_us, alternative_us = map(median, measured)
    return {"native_us": native_us, "candidate_us": alternative_us, "pairs_us": measured,
            "relative_pct": 100 * (alternative_us / native_us - 1)}


def check(actual, reference):
    a, b = actual.view(torch.int16), reference.view(torch.int16)
    return 0 if a.equal(b) else int((a != b).sum().item())


def choose(kernel, hidden, reference, seeded, weight, launches):
    proposals = designs(launches)
    if not proposals:
        return None, []
    results, allowed = [], []
    seeded_reference = F.linear(seeded, weight)
    for plan in proposals:
        result = kernel.project(hidden, weight, plan)
        difference = check(result, reference)
        record = {"plan": asdict(plan), "different_actual": difference}
        if difference == 0:
            different_seeded = check(kernel.project(seeded, weight, plan), seeded_reference)
            record["different_seeded"] = different_seeded
            if different_seeded == 0:
                times = local_times(lambda: F.linear(hidden, weight),
                                    lambda option=plan: kernel.project(hidden, weight, option))
                record["timing"] = times
                if times["candidate_us"] <= (1 - MIN_SPEEDUP) * times["native_us"]:
                    allowed.append((times["candidate_us"], plan))
        results.append(record)
    return (min(allowed, key=lambda each: each[0])[1] if allowed else None), results


def projection_weights(runtime):
    return {f"slot_qk_{i + 1:02d}_{side}": w for i, pair in enumerate(runtime.pairs)
            for side, w in zip(("Q", "K"), pair.weights, strict=True)}


def prepare(args, model, runtime, requests, ids):
    out = args.output
    kernel = SlotProjectionKernel(args.binary, model.device)
    weights = projection_weights(runtime)
    names = {w.data_ptr(): name for name, w in weights.items()}
    service = SimpleNamespace(prefill=lambda x, _: model(x, use_cache=True, logits_to_keep=1))
    by_length = {}
    for i, row in enumerate(requests):
        by_length.setdefault(len(row["prompt"]), []).append(i)
    generator = torch.Generator(device=model.device).manual_seed(SEED)
    registration, accepted = {}, {}
    for n, indexes in sorted(by_length.items()):
        training, heldout = indexes
        frames, trace = collect(service, runtime, ids[training], names, profile=True)
        seeded = torch.randn((1, n, 4096), dtype=torch.bfloat16, device=model.device, generator=generator)
        # Also exercise broad BF16 exponents and signs without using a calibration corpus.
        exponent = torch.randint(-6, 7, (1, n, 1), device=seeded.device, generator=generator)
        seeded.mul_(torch.exp2(exponent.float()).to(torch.bfloat16))
        choices, evidence = {}, {}
        for name, (hidden, reference) in frames.items():
            plan, candidates = choose(kernel, hidden, reference, seeded, weights[name], trace[name])
            if plan is not None:
                choices[name] = plan
            evidence[name] = {"logical_columns": reference.shape[-1], "native": trace[name],
                              "checked_elements": reference.numel(), "candidates": candidates,
                              "selection": asdict(plan) if plan else None}
        del frames, seeded
        evaluations, _ = collect(service, runtime, ids[heldout], names)
        qualified = {}
        for name, plan in choices.items():
            hidden, reference = evaluations[name]
            difference = check(kernel.project(hidden, weights[name], plan), reference)
            evidence[name]["different_heldout"] = difference
            if difference == 0:
                qualified[name] = plan
            else:
                evidence[name]["selection"] = None
        del evaluations
        accepted[n] = qualified
        registration[n] = {"selection_document": requests[training]["id"], "heldout_document": requests[heldout]["id"],
                            "registered": len(qualified), "comparisons": evidence}
        save(out / "registration.json", registration)
        print(args.domain, n, len(qualified), "of 64 exact faster plans", flush=True)

    plans = [p for chosen in accepted.values() for p in chosen.values()]
    if not plans:
        raise ValueError("The experiment found no exact and faster CUDA dispatch")
    save(out / "registry.json", {"plans": {n: {name: asdict(plan) for name, plan in chosen.items()}
                                            for n, chosen in accepted.items()},
                                 "registered": len(plans),
                                 "plan_counts": Counter(f"mma{p.instruction_k}:{p.order}" for p in plans)})


def attach(args, runtime, requests, device, qualifications):
    weights = projection_weights(runtime)
    chosen = qualifications["plans"]
    phases = {(weights[name].data_ptr(), int(n)): ProjectionPlan(**spec)
              for n, entries in chosen.items() for name, spec in entries.items()}
    workspace = max(spec["parts"] * int(n) * ((weights[name].shape[0] + 7) // 8 * 8)
                    for n, entries in chosen.items() for name, spec in entries.items())
    kernel = SlotProjectionKernel(args.binary, device)
    kernel.reserve(workspace)
    kept = {name for entries in chosen.values() for name in entries}
    expected = sum(len(chosen[str(len(row["prompt"]))]) for row in requests)
    save(args.output / "dispatch.json", {"registered": len(phases), "projections": len(kept),
                                         "workspace_bytes": kernel.workspace.nbytes,
                                         "buffered_weights_bytes": 0, "expected_calls": expected})
    return SlotProjectionDispatch(kernel, phases), expected


@torch.inference_mode()
def qualify(args):
    torch.cuda.set_device(args.gpu)
    torch.use_deterministic_algorithms(True)
    device = torch.device(f"cuda:{args.gpu}")
    plan = benchmark.freeze(args.domain, args.output, args.rounds, device, args.requests)
    requests = plan["requests"]
    plan["scope"] = ("Register native-sensitive dispatch using the first real document and a seeded BF16 tensor. "
                     "Check the second real document independently, then write a portable shape registry. "
                     "Local timing is eager and shares the candidate's reusable FP32 workspace.")
    for name in (Path(__file__), args.binary, Path("scripts/olmo3_slot_parallel_projection.cu"),
                 Path("src/drydistill/olmo3_slot_projection_dispatch.py"), Path(epilogue.__file__)):
        plan["sha256"][str(name)] = sha256(name)
    save(args.output / "protocol.json", plan)
    ids = [torch.tensor([row["prompt"]], device=device) for row in requests]
    model = benchmark.load_checkpoint(benchmark.STUDENT, device)
    runtime = epilogue.CompactOlmo3SlotPrefillRotary(model)
    with olmo_layer_rope(model):
        prepare(args, model, runtime, requests, ids)
    save(args.output / "qualification.json", {"sha256": {
        name: sha256(args.output / name) for name in ("protocol.json", "registration.json", "registry.json")
    }})


def run(args):
    freeze, stream, decoder = benchmark.freeze, benchmark.stream, benchmark.HeadMajorDecoder
    saved_cache, parity = {}, {}
    frozen = json.loads((args.registry / "qualification.json").read_text())
    if any(sha256(args.registry / name) != digest for name, digest in frozen["sha256"].items()):
        raise ValueError("The projection qualification did not match its receipts")
    qualified_protocol = json.loads((args.registry / "protocol.json").read_text())
    if any(sha256(path) != digest for path, digest in qualified_protocol["sha256"].items()):
        raise ValueError("The projection qualification is from a different source or compiled binary")
    qualifications = json.loads((args.registry / "registry.json").read_text())
    dense_reference = DENSE_REPORT / f"{args.domain}_matched_dense"
    dense_lock = json.loads((dense_reference / "protocol.json").read_text())
    dense_receipt = json.loads((dense_reference / "outcome.json").read_text())
    if any(sha256(dense_reference / name) != digest for name, digest in dense_receipt["pins"].items()):
        raise ValueError("The previous exact dense qualification did not match its receipts")
    dense_ids = json.loads((dense_reference / "parity.json").read_text())["teacher"]["output_ids"]

    def protocol(*a, **kw):
        plan = freeze(*a, **kw)
        previous = REPORT / f"{args.domain}_restore" / "protocol.json"
        if (plan["requests"] != json.loads(previous.read_text())["requests"]
                or plan["requests"] != dense_lock["requests"] or plan["requests"] != qualified_protocol["requests"]
                or plan["device"] != qualified_protocol["device"]):
            raise ValueError("This comparison must use the established mixed slot queue")
        plan["scope"] += (" Both student arms use exact compact prefill RMS/RoPE and the same skip-empty decode. "
                          "Register only known CUTLASS families, matching native MMA shape, K-tile boundaries "
                          "and final rounding. Select by two exact witnesses and at least 5% local eager savings. "
                          "Check the second real document of each length independently prior to whole-model timing. "
                          "Both dense arms use the previously bitwise-qualified fused dense prefill and the same graph.")
        for source in (previous, Path(__file__), args.binary, Path("scripts/olmo3_slot_parallel_projection.cu"),
                       Path("src/drydistill/olmo3_slot_projection_dispatch.py"), Path(epilogue.__file__),
                       Path("src/drydistill/olmo3_dense_slot_rotary.py"), dense_reference / "outcome.json",
                       args.registry / "qualification.json"):
            plan["sha256"][str(source)] = sha256(source)
        save(args.output / "protocol.json", plan)
        return plan

    def measured(service, requests, inputs, capture, *, audit=False):
        if not service.decoder.packed:
            if not hasattr(service, "dense_prefill"):
                service.dense_prefill = DenseOlmo3SlotPrefillRotary(service.model)
            before = service.dense_prefill.calls
            with service.dense_prefill.active():
                result, proof = stream(service, requests, inputs, capture, audit=audit)
            calls = service.dense_prefill.calls - before
            if calls != len(requests) * len(service.model.model.layers) or result["output_ids"] != dense_ids:
                raise ValueError("The exact dense control left its prior qualified execution")
            return result, proof
        if not hasattr(service, "compact_prefill"):
            service.compact_prefill = epilogue.CompactOlmo3SlotPrefillRotary(service.model)
            service.dispatch, service.expected = attach(args, service.compact_prefill, requests,
                                                        service.model.device, qualifications)
        experimental = capture[0] is service.decoder.graph
        observer = fusion.SlotCacheAudit(service, requests, inputs, saved_cache, verify=experimental) if audit else None
        dispatch_before = service.dispatch.used
        projection = patch.object(epilogue, "F", SimpleNamespace(linear=service.dispatch.linear))
        with (service.compact_prefill.active(), projection if experimental else nullcontext(),
              observer.active() if observer else nullcontext()):
            result, proof = stream(service, requests, inputs, capture, audit=audit)
        result["exact_replacement_calls"] = service.dispatch.used - dispatch_before
        if result["exact_replacement_calls"] != (service.expected if experimental else 0):
            raise ValueError("Registered GEMM dispatch did not match the frozen number of actual calls")
        if observer:
            parity["replacement" if experimental else "original"] = observer.counts
            if experimental:
                if saved_cache or parity["replacement"] != parity["original"]:
                    raise ValueError("Completed/prefilled cache audit coverage changed")
                save(args.output / "cache_parity.json", parity)
        return result, proof

    benchmark.freeze, benchmark.stream, benchmark.HeadMajorDecoder = protocol, measured, fusion.SameDecode
    try:
        benchmark.run(args)
        outcome = args.output / "outcome.json"
        result = json.loads(outcome.read_text())
        for name in ("cache_parity.json", "dispatch.json"):
            result["pins"][name] = sha256(args.output / name)
        save(outcome, result)
    finally:
        benchmark.freeze, benchmark.stream, benchmark.HeadMajorDecoder = freeze, stream, decoder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(benchmark.DATA), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args()
    if args.qualify:
        qualify(args)
    else:
        if args.registry is None:
            parser.error("Provide a separate --qualify output with --registry")
        run(args)
