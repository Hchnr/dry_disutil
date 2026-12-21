"""Measure graph memory reuse and unseen-length fallback on BF16 OLMo 3 serving."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack, nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_graph as previous
import numpy as np
import torch
from bench_olmo3_slot_prefill_matched_dense import DenseCacheAudit

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_prefill_pool import SlotPrefillGraphPool
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

ARMS = ("teacher_private", "teacher_shared", "student_private", "student_shared", "student_eager")
PANELS = ("known", "mixed")
REPORT = Path("reports/query_compact/olmo3_slot_prefill_graph")


def freeze(args):
    plan, catalog = bounded.ready(args)
    source = REPORT / args.domain
    old = json.loads((source / "protocol.json").read_text())
    receipt = json.loads((source / "outcome.json").read_text())
    if old["requests"] != plan["requests"] or old["capacity"] != plan["capacity"] or not receipt["exact"]:
        raise ValueError("The graph pool experiment requires the qualified prior queue")
    if any(sha256(source / name) != digest for name, digest in receipt["pins"].items()):
        raise ValueError("The prior graph experiment receipt changed")
    known = plan["requests"]
    mixed = [dict(row, prompt=row["prompt"][i % 2:]) for i, row in enumerate(known)]
    lengths = {len(row["prompt"]) for row in known}
    if len(lengths) != 8 or sum(len(row["prompt"]) not in lengths for row in mixed) != len(known) // 2:
        raise ValueError("Expected eight captured lengths and eight unseen-length requests")
    plan["mixed_prefix_trim_by_request"] = [i % 2 for i in range(len(known))]
    plan["capture_order"] = {"private": sorted(lengths), "shared": sorted(lengths, reverse=True)}
    plan["timing_orders"] = [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)]
    plan["scope"] += (" The known panel reuses the original requests; the mixed panel prospectively removes one "
                      "first prompt token for odd request indices, without changing the same real continuation "
                      "or delivery limit. Each graph arm falls back to the equivalent eager path on misses. "
                      "Capture pools do not share inputs, outputs, K/V, or weights. Proofs run before timings.")
    plan["sha256"] |= {str(p): sha256(p) for p in (
        Path(__file__), source / "protocol.json", source / "outcome.json", Path(previous.__file__),
        Path("src/drydistill/olmo3_slot_prefill_pool.py"), Path("src/drydistill/olmo3_slot_prefill_graph.py"),
        args.registry / "qualification.json",
    )}
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan)
    return plan, catalog, {"known": known, "mixed": mixed}


def pool_stats(pools, device):
    segments = [s for pool in pools for s in torch.cuda.memory_snapshot(mempool_id=pool, include_traces=False)
                if s["device"] == device.index]
    if not segments:
        raise ValueError("The CUDA allocator did not expose any graph pool segments")
    return {"pool_count": len(pools), "segment_count": len(segments),
            "pool_reserved_bytes": sum(s["total_size"] for s in segments),
            "pool_active_bytes": sum(s["active_size"] for s in segments)}


def build(device, factory, pools):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    bank = factory()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return bank, {"seconds": perf_counter() - start,
                  "resident_delta_bytes": torch.cuda.memory_allocated(device) - before,
                  "reserved_delta_bytes": torch.cuda.memory_reserved(device) - reserved,
                  "peak_increment_bytes": torch.cuda.max_memory_allocated(device) - before,
                  **pool_stats(pools(bank), device)}


def compare(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = (("teacher_shared", "teacher_private"), ("student_shared", "student_private"),
             ("student_shared", "teacher_shared"), ("student_shared", "teacher_private"),
             ("student_shared", "student_eager"), ("student_private", "teacher_private"))
    result = {}
    for key in previous.METRICS:
        points = [{label: row["arms"][label][key] for label in ARMS} for row in rows]
        result[key] = {"median": {arm: median(row[arm] for row in points) for arm in ARMS},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (row[a] / row[b] - 1) for row in points], rng)
                           for a, b in pairs if all(row[b] > 0 for row in points)}}
    return result


def quality(teacher, student, requests, device):
    a = np.asarray(serving.quality(teacher, requests, device))
    b = np.asarray(serving.quality(student, requests, device))
    target = np.asarray([len(row["continuation"]) for row in requests])
    rng = np.random.default_rng(serving.SEED)
    resamples = rng.integers(len(a), size=(10000, len(a)))
    ratios = 100 * np.expm1((b[resamples] - a[resamples]).sum(axis=1) / target[resamples].sum(axis=1))
    interval = np.quantile(ratios, [0.025, 0.975]).tolist()
    return {"teacher_ppl": float(np.exp(a.sum() / target.sum())), "student_ppl": float(np.exp(b.sum() / target.sum())),
            "student_vs_teacher_pct": float(100 * np.expm1((b - a).sum() / target.sum())),
            "document_cluster_ci95_pct": interval, "passes_two_percent_upper_bound": interval[1] <= 2,
            "targets": int(target.sum()), "documents": [row["id"] for row in requests],
            "per_doc_teacher_nll": a.tolist(), "per_doc_student_nll": b.tolist()}


@torch.inference_mode()
def run(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    plan, catalog, requests = freeze(args)
    inputs = {panel: [torch.tensor([r["prompt"]], device=device) for r in requests[panel]] for panel in PANELS}
    examples = {ids.shape[1]: ids for ids in reversed(inputs["known"])}
    teacher = serving.load_checkpoint(serving.TEACHER, device)
    student = serving.load_checkpoint(serving.STUDENT, device)
    counts = [sum(p.numel() for p in m.parameters()) for m in (teacher, student)]
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("The qualified teacher/student did not load")
    save(args.output / "mixed_continuation_ppl.json", quality(teacher, student, requests["mixed"], device))

    with ExitStack() as live_rope:
        for model in (teacher, student):
            live_rope.enter_context(olmo_layer_rope(model))
        teacher_decoder = StaticDecoder(teacher, serving.BATCH, plan["capacity"], packed=False)
        student_decoder = fusion.SameDecode(student, serving.BATCH, plan["capacity"])
        services = {"teacher": serving.SlotService(teacher_decoder, serving.FlashPrefillLayer),
                    "student": serving.SlotService(student_decoder, _DirectPrefillLayer)}
        eager = {role: service.prefill for role, service in services.items()}
        dense, thin = DenseOlmo3SlotPrefillRotary(teacher), epilogue.CompactOlmo3SlotPrefillRotary(student)
        services["student"].compact_prefill = thin
        dispatch, _ = bounded.attach(args, plan, catalog, services["student"])
        student_dispatch = {
            int(length): len(projectors) for length, projectors in catalog["plans"].items()
        }
        scopes = {"teacher": lambda: previous.captured_scope(dense),
                  "student": lambda: previous.captured_scope(thin, dispatch)}
        setup, banks = {}, {}
        for role, service in services.items():
            factories = {"private": partial(previous.Bank, service.decoder, examples, scopes[role]),
                         "shared": partial(SlotPrefillGraphPool, service.decoder, examples, scopes[role], eager[role])}
            for impl, factory in factories.items():
                arm = f"{role}_{impl}"
                banks[arm], setup[arm] = build(
                    device, factory, lambda bank: {entry.graph.pool() for entry in bank.entries.values()}
                )
                save(args.output / "graph_setup.json", setup)
                print(arm, setup[arm], flush=True)

        def measure(panel, arm, *, memory=None, verify=False):
            role, impl = arm.split("_")
            service = services[role]
            bank = banks.get(arm)
            routes = Counter()

            def prefill(ids, slot):
                n = ids.shape[1]
                hit = bank is not None and n in bank.entries
                routes[(n, slot, hit)] += 1
                if impl == "shared" or hit:
                    return bank(ids, slot)
                return eager[role](ids, slot)

            service.prefill = prefill
            observer = None
            if memory is not None:
                audit = DenseCacheAudit if role == "teacher" else fusion.SlotCacheAudit
                observer = audit(service, requests[panel], inputs[panel], memory, verify=verify)
            torch.cuda.synchronize(device)
            baseline_memory = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            before = dispatch.used
            try:
                with scopes[role](), observer.active() if observer is not None else nullcontext():
                    d = service.decoder
                    result, logits = serving.stream(service, requests[panel], inputs[panel], (d.graph, d.output),
                                                    audit=observer is not None)
            finally:
                service.prefill = eager[role]
            hit_count = sum(count for (_, _, hit), count in routes.items() if hit)
            expected_hits = sum(ids.shape[1] in examples for ids in inputs[panel]) if bank is not None else 0
            expected_projection = sum(student_dispatch.get(n, 0) * count for (n, _, hit), count in routes.items()
                                      if role == "student" and not hit)
            if hit_count != expected_hits or sum(routes.values()) != len(requests[panel]):
                raise ValueError("Unexpected graph coverage in the frozen queue")
            if dispatch.used - before != expected_projection:
                raise ValueError("Unexpected student eager projection route")
            result.update(graph_hits=hit_count, eager_prefills=len(requests[panel]) - hit_count,
                          eager_exact_projection_calls=expected_projection,
                          request_peak_extra_bytes=torch.cuda.max_memory_allocated(device) - baseline_memory,
                          resident_kv_bytes=d.cache_bytes())
            return result, logits, observer.counts if observer is not None else None, routes

        proofs, expected_ids = {}, {}
        for panel in PANELS:
            proofs[panel], expected_ids[panel] = {}, {}
            for role in services:
                memory = {}
                baseline = measure(panel, f"{role}_private", memory=memory)
                shared = measure(panel, f"{role}_shared", memory=memory, verify=True)
                count = previous.exact(baseline[:2], shared[:2])
                if memory or baseline[2] != shared[2] or baseline[3] != shared[3]:
                    raise ValueError("Graph sharing changed complete valid cache coverage or route")
                expected_ids[panel][role] = shared[0]["output_ids"]
                proofs[panel][role] = {"exact_logits": count, "exact_ids": shared[0]["delivered"],
                                      "cache": shared[2], "routes": {repr(k): v for k, v in shared[3].items()}}
                save(args.output / "parity.json", proofs)
                print(panel, role, "exact parity", count, shared[0]["delivered"], flush=True)

        runs = {panel: [] for panel in PANELS}
        for i, order in enumerate(plan["timing_orders"]):
            for panel in PANELS[i % 2:] + PANELS[:i % 2]:
                all_rounds = runs[panel]
                arms = {}
                for arm in order:
                    arms[arm], *_ = measure(panel, arm)
                    if arms[arm]["output_ids"] != expected_ids[panel][arm.split("_")[0]]:
                        raise ValueError("A timing arm changed actual generation")
                all_rounds.append({"order": order, "arms": arms})
                save(args.output / "rounds.json", runs)
                print(len(all_rounds), panel, {arm: round(r["total_ms"], 2) for arm, r in arms.items()}, flush=True)
        save(args.output / "result.json", {panel: compare(rows) for panel, rows in runs.items()})
        names = ("protocol.json", "graph_setup.json", "dispatch.json", "parity.json", "rounds.json", "result.json",
                 "mixed_continuation_ppl.json")
        save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                           "pins": {name: sha256(args.output / name) for name in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    run(parser.parse_args())
