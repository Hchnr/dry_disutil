"""Measure exact shared-memory Q/K processing and synthetic-ID graph priming."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_neighbor_projection as neighbor
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_graph as original
import bench_olmo3_slot_prefill_pool as pooled
import bench_olmo3_slot_prefill_wave as wave
import numpy as np
import torch
from bench_olmo3_slot_prefill_matched_dense import DenseCacheAudit

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_prefill_pool import SlotPrefillGraphPool
from drydistill.olmo3_slot_prefill_priority import SerialSlotPrefill
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

MODES = ("original", "fused", "primed")
ARMS = tuple(f"{role}_{mode}" for role in ("teacher", "student") for mode in MODES)
SOURCE = Path("reports/query_compact/olmo3_neighbor_projection")


def freeze(args):
    plan, parent, mixed, _ = neighbor.frozen(args)
    path = SOURCE / args.domain
    old = json.loads((path / "protocol.json").read_text())
    neighbor.verify_receipt(path, "outcome.json")
    if (old["requests"] != plan["requests"] or old["parent_shapes"] != {str(k): v for k, v in plan["parent_shapes"].items()}
            or old["mixed_prefix_trim_by_request"] != plan["mixed_prefix_trim_by_request"]):
        raise ValueError("Short shape priming must reuse the previously frozen neighbor scope")
    projection_plans = parent["plans"]
    plan["neighbor_policy"] = "native" if args.domain == "c4" else "prior_exact"
    sources = [args.rms_binary, Path(__file__), Path(wave.__file__), path / "outcome.json", path / "protocol.json",
               Path("scripts/olmo3_slot_shared_rms_rope.cu"), Path("src/drydistill/olmo3_slot_shared_rms_rope.py")]
    if args.domain == "pg19":
        neighbor.verify_receipt(args.neighbors, "qualification.json")
        sources.append(args.neighbors / "qualification.json")
        projection_plans = projection_plans | json.loads((args.neighbors / "registry.json").read_text())["plans"]
    plan["sha256"] |= {str(p): sha256(p) for p in sources}
    plan["shared_layout"] = {"teacher": args.dense_layout, "student": args.compact_layout}
    plan["additional_graph_lengths"] = sorted(plan["parent_shapes"])
    plan["synthetic_prime_id"] = 1
    plan["timing_orders"] = [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)]
    plan["scope"] += (" Compare the original short-first bank, a one-launch native-order RMS and RoPE, and "
                      "the original epilogue with four additional short shapes captured from a scalar synthetic ID. "
                      "No service prompt enters capture. Both roles receive each optimization, and timed queues "
                      "exclude startup. PG19 retains its registered eager neighbor path. C4 retains native eager "
                      "on those lengths because its prior queue slowed.")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan)
    return plan, projection_plans, mixed


def summary(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = [(f"{role}_{opt}", f"{role}_original") for role in ("teacher", "student") for opt in MODES[1:]]
    pairs += [(f"student_{a}", f"teacher_{b}") for a in MODES for b in MODES]
    result = {}
    for k in wave.METRICS:
        values = {arm: [row["arms"][arm][k] for row in rows] for arm in ARMS}
        result[k] = {"median": {arm: median(v) for arm, v in values.items()},
                     "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                         [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                         for a, b in pairs}}
    return result


def make_bank(service, runtime, projection, lengths, prime):
    scope = partial(original.captured_scope, runtime, projection)

    def eager(ids, slot):
        with scope():
            return service.prefill(ids, slot)

    examples = {n: torch.full((1, n), prime, device=service.decoder.device) for n in lengths}
    return SlotPrefillGraphPool(service.decoder, examples, scope, eager)


@torch.inference_mode()
def run(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    plan, catalog, requests = freeze(args)
    inputs = [torch.tensor([r["prompt"]], device=device) for r in requests]
    known = set(plan["prior_graph_lengths"])
    prime = plan["synthetic_prime_id"]
    teacher = serving.load_checkpoint(serving.TEACHER, device)
    student = serving.load_checkpoint(serving.STUDENT, device)
    counts = [sum(p.numel() for p in m.parameters()) for m in (teacher, student)]
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("The qualified teacher/student did not load")
    kernels = {role: SharedRMSRoPE(args.rms_binary, device, cooperative=layout == "cta")
               for role, layout in plan["shared_layout"].items()}
    if not all(k.supported for k in kernels.values()):
        raise ValueError("The native reduction must run on the exact supported ATen and CUDA build")

    with ExitStack() as live:
        for model in (teacher, student):
            live.enter_context(olmo_layer_rope(model))
        d = StaticDecoder(teacher, serving.BATCH, plan["capacity"], packed=False)
        s = fusion.SameDecode(student, serving.BATCH, plan["capacity"])
        services = {"teacher": serving.SlotService(d, serving.FlashPrefillLayer),
                    "student": serving.SlotService(s, _DirectPrefillLayer)}
        services["student"].compact_prefill = epilogue.CompactOlmo3SlotPrefillRotary(student)
        dispatch, _ = bounded.attach(args, plan, {"plans": catalog}, services["student"])
        setup, assets = {}, {}
        expected_projection = sum(len(catalog.get(str(x.shape[1]), {})) for x in inputs if x.shape[1] not in known)
        for role, service in services.items():
            dense = role == "teacher"
            ctor = DenseOlmo3SlotPrefillRotary if dense else epilogue.CompactOlmo3SlotPrefillRotary
            project = None if dense else dispatch
            for mode in MODES:
                runtime = (SharedSlotPrefillRotary(service.model, kernels[role], dense=dense) if mode == "fused"
                           else ctor(service.model))
                lengths = known | set(plan["additional_graph_lengths"]) if mode == "primed" else known
                factory = partial(make_bank, service, runtime, project, lengths, prime)
                bank, stats = pooled.build(device, factory, lambda bank: {bank.pool})
                if mode == "fused" and runtime.fused_calls != 3 * len(lengths) * len(runtime.pairs):
                    raise ValueError("The new RMS kernel did not cover every captured prefill layer")
                arm = f"{role}_{mode}"
                setup[arm] = stats | {"captured_lengths": sorted(lengths),
                                      "fused_epilogue_capture_calls": getattr(runtime, "fused_calls", 0)}
                assets[arm] = (runtime, lengths, SerialSlotPrefill(bank, short_first=True))
                save(args.output / "graph_setup.json", setup)
                print(arm, stats, flush=True)

        def measure(arm, audit=None):
            role, mode = arm.split("_")
            runtime, lengths, method = assets[arm]
            misses = sum(x.shape[1] not in lengths for x in inputs)
            before, fused_before = dispatch.used, getattr(runtime, "fused_calls", 0)
            result, proof = wave.run_queue(services[role], method, requests, inputs, audit=audit)
            used = dispatch.used - before
            fused = getattr(runtime, "fused_calls", 0) - fused_before
            if used != (expected_projection if role == "student" and mode != "primed" else 0):
                raise ValueError("The measured route left the frozen projection policy")
            if fused != (misses * len(runtime.pairs) if mode == "fused" else 0):
                raise ValueError("The measured route left the expected RMS coverage")
            result.update(graph_prefills=len(inputs) - misses, eager_projection_calls=used, eager_fused_layers=fused)
            return result, proof

        witnesses, expected = {}, {}
        for role, service in services.items():
            memory = {}
            audit = DenseCacheAudit if role == "teacher" else fusion.SlotCacheAudit
            reference = audit(service, requests, inputs, memory, verify=False)
            base = measure(f"{role}_original", reference)
            expected[role] = base[0]["output_ids"]
            witnesses[role] = {}
            for mode in MODES[1:]:
                saved = dict(memory)
                verifier = audit(service, requests, inputs, saved, verify=True)
                candidate = measure(f"{role}_{mode}", verifier)
                n = wave.match(base, candidate)
                if saved or reference.counts != verifier.counts or base[0]["arrival_routes"] != candidate[0]["arrival_routes"]:
                    raise ValueError("The tested path changed cache visibility or admission order")
                witnesses[role][mode] = {"exact_logits": n, "exact_ids": candidate[0]["delivered"],
                                          "cache": verifier.counts, "graph_prefills": candidate[0]["graph_prefills"]}
                save(args.output / "parity.json", witnesses)
                print(role, mode, "full BF16, K/V and deliveries match", n, flush=True)

        rows = []
        for order in plan["timing_orders"]:
            arms = {}
            for arm in order:
                role = arm.split("_")[0]
                arms[arm], _ = measure(arm)
                if arms[arm]["output_ids"] != expected[role]:
                    raise ValueError("A timed queue changed its output IDs")
            rows.append({"order": order, "arms": arms})
            save(args.output / "rounds.json", rows)
            print(len(rows), {a: [round(r[k], 2) for k in ("first_wave_median_ms", "total_ms")]
                             for a, r in arms.items()}, flush=True)
        save(args.output / "result.json", summary(rows))
        names = ("protocol.json", "graph_setup.json", "dispatch.json", "parity.json", "rounds.json", "result.json")
        save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                           "pins": {name: sha256(args.output / name) for name in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    for key in ("binary", "rms-binary", "registry", "neighbors", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--dense-layout", choices=("warp", "cta"), default="cta")
    parser.add_argument("--compact-layout", choices=("warp", "cta"), default="cta")
    parser.add_argument("--rounds", type=int, default=6)
    run(parser.parse_args())
