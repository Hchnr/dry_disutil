"""Compare host-visible first-token delivery for serial and multi-stream slot prefill."""

import argparse
import json
from collections import Counter, deque
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_graph as previous
import bench_olmo3_slot_prefill_pool as pooled
import numpy as np
import torch
from bench_olmo3_slot_prefill_matched_dense import DenseCacheAudit

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_prefill_pool import SlotPrefillGraphPool
from drydistill.olmo3_slot_prefill_wave import SlotPrefillWave, partition_lengths
from drydistill.olmo3_slot_projection_dispatch import SlotProjectionDispatch
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

ARMS = ("teacher_fifo", "teacher_short", "teacher_dual", "student_fifo", "student_short", "student_dual")
PANELS = ("known", "mixed")
REPORT = Path("reports/query_compact/olmo3_slot_prefill_pool")
METRICS = ("first_wave_first_ms", "first_wave_median_ms", "first_wave_ms", "prefill_ms", "decode_ms",
           "total_ms", "tokens_per_second")


def freeze(args):
    plan, plans = bounded.ready(args)
    prior = REPORT / args.domain
    old = json.loads((prior / "protocol.json").read_text())
    receipt = json.loads((prior / "outcome.json").read_text())
    if not receipt["exact"] or old["requests"] != plan["requests"] or old["capacity"] != plan["capacity"]:
        raise ValueError("Expected the previously qualified independent queue")
    if any(sha256(prior / name) != digest for name, digest in receipt["pins"].items()):
        raise ValueError("The preceding shared-pool outcome was modified")
    known = plan["requests"]
    trims = old["mixed_prefix_trim_by_request"]
    mixed = [dict(row, prompt=row["prompt"][i:]) for i, row in zip(trims, known, strict=True)]
    assignment = partition_lengths({len(row["prompt"]) for row in known}, 2)
    plan["dual_length_lane"] = assignment
    plan["mixed_prefix_trim_by_request"] = trims
    plan["timing_orders"] = [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)]
    plan["scope"] += (" All sixteen requests arrive as a burst. Select the same free slots and requests in FIFO order. "
                      "The tested streams may submit shorter admitted prompts first. A token is delivered on the CPU "
                      "when its stream event completes and pinned argmax becomes readable. Decode waits for the "
                      "whole admitted wave. Both models receive the same scheduling, with independently owned "
                      "concurrent graph and compact-projection scratch and an exact eager fallback on unknown lengths.")
    plan["sha256"] |= {str(p): sha256(p) for p in (
        Path(__file__), prior / "protocol.json", prior / "outcome.json", prior / "mixed_continuation_ppl.json",
        Path(previous.__file__), Path(pooled.__file__), Path("src/drydistill/olmo3_slot_prefill_graph.py"),
        Path("src/drydistill/olmo3_slot_prefill_pool.py"), Path("src/drydistill/olmo3_slot_prefill_wave.py"),
        args.registry / "qualification.json",
    )}
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan)
    return plan, plans, {"known": known, "mixed": mixed}


def run_queue(service, prefill, requests, inputs, *, audit=None):
    d = service.decoder
    stop = service.model.config.eos_token_id
    stops = {stop} if isinstance(stop, int) else set(stop)
    pad = service.model.config.pad_token_id
    limits = [r["limit"] for r in requests]
    active = [None] * d.batch
    positions = [0] * d.batch
    latest = [pad] * d.batch
    ids = [[] for _ in requests]
    ttft = [None] * len(requests)
    reasons = [None] * len(requests)
    pending = deque(range(len(requests)))
    proof, routes, lane_counts = {}, {}, []
    prefill_seconds = decode_seconds = 0.0
    occupancy = []
    start = perf_counter()

    def deliver(slot, token, logits):
        i = active[slot]
        if audit is not None:
            proof[i, len(ids[i])] = logits.contiguous().cpu()
        ids[i].append(token)
        if token in stops or len(ids[i]) == limits[i]:
            reasons[i] = "eos" if token in stops else "length"
            if audit is not None:
                audit.snapshot("completed", slot, i, positions[slot])
            active[slot], positions[slot], latest[slot] = None, 0, pad
        else:
            latest[slot] = token

    while pending or any(i is not None for i in active):
        jobs = []
        for slot, i in enumerate(active):
            if i is None and pending:
                index = pending.popleft()
                active[slot] = index
                positions[slot] = inputs[index].shape[1]
                jobs.append((slot, inputs[index]))
        if jobs:
            issued = perf_counter()
            lanes = Counter()
            for slot, token, logits, lane, ready in prefill(jobs):
                i = active[slot]
                ttft[i] = 1e3 * (ready - start)
                routes[i] = [slot, lane, positions[slot]]
                lanes[lane] += 1
                if audit is not None:
                    audit.snapshot("prefilled", slot, i, positions[slot])
                deliver(slot, token, logits)
            lane_counts.append(dict(lanes))
            prefill_seconds += perf_counter() - issued
        current = [(slot, i) for slot, i in enumerate(active) if i is not None]
        if current:
            occupancy.append(len(current))
            step_start = perf_counter()
            logits = service.step(latest, positions, (d.graph, d.output))
            tokens = logits.argmax(-1).tolist()
            decode_seconds += perf_counter() - step_start
            for slot, _ in current:
                positions[slot] += 1
                deliver(slot, tokens[slot], logits[slot:slot + 1])
    total = perf_counter() - start
    first = ttft[:d.batch]
    delivered = sum(map(len, ids))
    return {"first_wave_first_ms": min(first), "first_wave_median_ms": median(first), "first_wave_ms": max(first),
            "total_ms": 1e3 * total, "prefill_ms": 1e3 * prefill_seconds, "decode_ms": 1e3 * decode_seconds,
            "ttft_ms": ttft, "output_ids": ids, "finish_reasons": reasons, "delivered": delivered,
            "decode_steps": len(occupancy), "full_occupancy_steps": occupancy.count(d.batch),
            "tokens_per_second": delivered / total, "lane_prefills": lane_counts, "arrival_routes": routes}, proof


def match(baseline, candidate):
    expected, original = baseline
    actual, observed = candidate
    if (expected["output_ids"] != actual["output_ids"] or expected["finish_reasons"] != actual["finish_reasons"]
            or actual["decode_steps"] != expected["decode_steps"] or observed.keys() != original.keys()):
        raise ValueError("Parallel admission changed delivery or decode coverage")
    for key in original:
        if not serving.bitwise(original[key], observed[key]):
            raise ValueError(f"Parallel admission changed BF16 logits at request/token {key}")
    return sum(x.numel() for x in observed.values())


def summary(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = [(f"{role}_{a}", f"{role}_{b}") for role in ("teacher", "student")
             for a, b in (("short", "fifo"), ("dual", "short"), ("dual", "fifo"))]
    pairs += [(f"student_{a}", f"teacher_{b}") for a in ("fifo", "short", "dual") for b in ("fifo", "short", "dual")]
    output = {}
    for key in METRICS:
        values = {arm: [row["arms"][arm][key] for row in rows] for arm in ARMS}
        output[key] = {"median": {arm: median(value) for arm, value in values.items()},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                           for a, b in pairs}}
    return output


def make_bank(owner, stream, shapes, runtime_type, service, projection):
    if stream != owner:
        stream.wait_stream(owner)
    with torch.cuda.stream(stream):
        runtime = runtime_type(service.model)
        scope = partial(previous.captured_scope, runtime, projection)

        def eager(ids, slot):
            with scope():
                return service.prefill(ids, slot)

        bank = SlotPrefillGraphPool(service.decoder, shapes, scope, eager)
    if stream != owner:
        owner.wait_stream(stream)
    return bank


@torch.inference_mode()
def run(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    plan, catalog, requests = freeze(args)
    inputs = {panel: [torch.tensor([r["prompt"]], device=device) for r in requests[panel]] for panel in PANELS}
    examples = {ids.shape[1]: ids for ids in reversed(inputs["known"])}
    dual_assignment = plan["dual_length_lane"]
    teacher = serving.load_checkpoint(serving.TEACHER, device)
    student = serving.load_checkpoint(serving.STUDENT, device)
    counts = [sum(p.numel() for p in model.parameters()) for model in (teacher, student)]
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("The qualified teacher/student did not load")

    with ExitStack() as live:
        for model in (teacher, student):
            live.enter_context(olmo_layer_rope(model))
        teacher_decoder = StaticDecoder(teacher, serving.BATCH, plan["capacity"], packed=False)
        student_decoder = fusion.SameDecode(student, serving.BATCH, plan["capacity"])
        services = {"teacher": serving.SlotService(teacher_decoder, serving.FlashPrefillLayer),
                    "student": serving.SlotService(student_decoder, _DirectPrefillLayer)}
        thin = epilogue.CompactOlmo3SlotPrefillRotary(student)
        services["student"].compact_prefill = thin
        dispatch, _ = bounded.attach(args, plan, catalog, services["student"])
        other = BoundedSlotProjectionKernel(args.binary, device, bounded.CAPACITY_BYTES)
        other.reserve(dispatch.kernel.workspace.numel())
        second = SlotProjectionDispatch(other, dispatch.phases)
        workspaces = [x.kernel.workspace.data_ptr() for x in (dispatch, second)]
        if len(set(workspaces)) != 2:
            raise ValueError("Concurrent projection workspaces cannot alias")
        setup = {"student_extra_projection_workspace_bytes": other.workspace.nbytes}
        methods = {}
        for role, service in services.items():
            owner = torch.cuda.current_stream(device)
            make_runtime = DenseOlmo3SlotPrefillRotary if role == "teacher" else epilogue.CompactOlmo3SlotPrefillRotary

            d0 = dispatch if role == "student" else None
            d1 = second if role == "student" else None
            role_banks = {}
            for variant, allocation, projection in (
                ("fifo", examples, d0), ("short", examples, d0),
                ("dual0", {n: ids for n, ids in examples.items() if dual_assignment[n] == 0}, d0),
                ("dual1", {n: ids for n, ids in examples.items() if dual_assignment[n] == 1}, d1),
            ):
                lane = owner if variant == "fifo" else torch.cuda.Stream(device=device)
                factory = partial(make_bank, owner, lane, allocation, make_runtime, service, projection)
                before = projection.used if projection is not None else 0
                role_banks[variant], setup[f"{role}_{variant}"] = pooled.build(
                    device, factory, lambda bank: {bank.pool},
                )
                if projection is not None:
                    calls = projection.used - before
                    expected_calls = 3 * sum(len(catalog["plans"].get(str(length), {})) for length in allocation)
                    if calls != expected_calls:
                        raise ValueError("A student prefill capture missed its exact projection route")
                    setup[f"{role}_{variant}"]["capture_exact_projection_calls"] = calls
            save(args.output / "graph_setup.json", setup)
            print(role, {k: v for k, v in setup.items() if k.startswith(role)}, flush=True)

            def serial(jobs, bank=role_banks["fifo"]):
                for slot, ids in jobs:
                    logits = bank(ids, slot)
                    token = logits.argmax(-1).item()
                    yield slot, token, logits, 0, perf_counter()

            methods[f"{role}_fifo"] = serial
            methods[f"{role}_short"] = SlotPrefillWave([role_banks["short"]], dict.fromkeys(examples, 0))
            methods[f"{role}_dual"] = SlotPrefillWave([role_banks["dual0"], role_banks["dual1"]], dual_assignment)
        proofs, expected = {}, {}
        for panel in PANELS:
            proofs[panel], expected[panel] = {}, {}
            for role, service in services.items():
                memory = {}
                observer = DenseCacheAudit if role == "teacher" else fusion.SlotCacheAudit
                ref = observer(service, requests[panel], inputs[panel], memory, verify=False)
                baseline = run_queue(service, methods[f"{role}_fifo"], requests[panel], inputs[panel], audit=ref)
                shared = {"fifo": [x for x in baseline[0]["arrival_routes"].values()]}
                expected[panel][role] = baseline[0]["output_ids"]
                # Compare every cache cell for both alternatives against the
                # same CPU snapshots, consuming only shallow references.
                for variant in ("short", "dual"):
                    saved = dict(memory)
                    trial = observer(service, requests[panel], inputs[panel], saved, verify=True)
                    candidate = run_queue(service, methods[f"{role}_{variant}"], requests[panel], inputs[panel], audit=trial)
                    logits = match(baseline, candidate)
                    if (saved or ref.counts != trial.counts
                            or any(s != baseline[0]["arrival_routes"][i][0]
                                   for i, (s, _, _) in candidate[0]["arrival_routes"].items())):
                        raise ValueError("The admission path changed audited cache coverage or moved a request")
                    shared[variant] = {"exact_logits": logits, "exact_ids": candidate[0]["delivered"],
                                       "cache": trial.counts, "routes": candidate[0]["arrival_routes"]}
                proofs[panel][role] = shared
                save(args.output / "parity.json", proofs)
                print(panel, role, "strict short and dual parity", logits, flush=True)

        rows = {panel: [] for panel in PANELS}
        for i, order in enumerate(plan["timing_orders"]):
            for panel in PANELS[i % 2:] + PANELS[:i % 2]:
                arms = {}
                for arm in order:
                    role = arm.split("_")[0]
                    data, _ = run_queue(services[role], methods[arm], requests[panel], inputs[panel])
                    if data["output_ids"] != expected[panel][role]:
                        raise ValueError("The timed admission changed delivered IDs")
                    arms[arm] = data
                rows[panel].append({"order": order, "arms": arms})
                save(args.output / "rounds.json", rows)
                print(len(rows[panel]), panel, {a: [round(r[k], 2) for k in ("first_wave_median_ms", "first_wave_ms", "total_ms")]
                                                 for a, r in arms.items()}, flush=True)
        save(args.output / "result.json", {panel: summary(rows[panel]) for panel in PANELS})
        names = ("protocol.json", "graph_setup.json", "dispatch.json", "parity.json", "rounds.json", "result.json")
        save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                           "pins": {k: sha256(args.output / k) for k in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    run(parser.parse_args())
