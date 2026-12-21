"""Compare ordered first-token delivery with synchronous and threaded prefill submission."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_wave as wave
import numpy as np
import pynvml
import torch
from bench_olmo3_slot_prefill_graph import captured_scope
from bench_olmo3_slot_prefill_matched_dense import DenseCacheAudit
from bench_olmo3_slot_shared_rms_rope import make_bank

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_slot_prefill_priority import SerialSlotPrefill
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo3_threaded_slot_prefill import ThreadedSlotPrefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

PRIOR = Path("reports/query_compact/olmo3_lossless_prompt_cache")
ROLES = ("teacher", "student")
MODES = ("serial", "scoped", "events", "threaded")
ARMS = tuple(f"{role}_{mode}" for mode in MODES for role in ROLES)


def read(root, name):
    return json.loads((root / f"{name}.json").read_text())


def freeze(args):
    prior = PRIOR / f"{args.domain}_unique"
    outcome = read(prior, "outcome")
    if not outcome["exact"] or any(sha256(prior / name) != digest for name, digest in outcome["pins"].items()):
        raise ValueError("Expected the frozen unique prompt scope and native PPL receipt")
    earlier = read(prior, "protocol")
    arrivals = earlier["arrivals"]
    docs = {key: earlier["documents"][key] for key in arrivals}
    if (len(docs) != 16 or len({row["id"] for row in docs.values()}) != 16
            or len({len(row["prompt"]) for row in docs.values()}) != 16):
        raise ValueError("This experiment requires an all-first-seen queue of distinct lengths")
    files = [Path(__file__), Path(wave.__file__), args.rms_binary, prior / "outcome.json", prior / "protocol.json",
             prior / "continuation_ppl.json", prior / "baseline.json", prior / "parity.json",
             serving.TEACHER / "tokenizer.json", serving.STUDENT / "mapping.json",
             Path("src/drydistill/olmo3_threaded_slot_prefill.py"),
             Path("src/drydistill/olmo3_slot_shared_rms_rope.py"),
             Path("src/drydistill/olmo3_slot_prefill_pool.py")]
    plan = {"domain": args.domain, "gpu": args.gpu, "capacity": earlier["capacity"], "graphs": earlier["graphs"],
            "arrivals": arrivals, "documents": docs, "limits": earlier["limits"],
            "timing_orders": [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)],
            "sha256": {str(f): sha256(f) for f in files},
            "scope": "First-seen full prompts with disabled prompt cache and fixed FIFO slot allocation. Both "
                     "models get the same CTA epilogue and synthetic-shape CUDA graphs. Strict same-queue slot, "
                     "publication order, valid KV and every actual BF16 logit. The scoped arm binds hooks per "
                     "wave. The events arm uses pinned readback with synchronous submission. The threaded arm "
                     "submits on the original CUDA stream and publishes each event in the same order."}
    if args.resume:
        if read(args.output, "protocol") != json.loads(json.dumps(plan)):
            raise ValueError("Resume requires the original shapes, executable and control order")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save(args.output / "protocol.json", plan)
    return plan, prior


def summary(rows):
    pairs = [(f"student_{a}", f"teacher_{b}") for a in MODES for b in MODES]
    pairs += [(f"{role}_{a}", f"{role}_{b}") for role in ROLES
              for a, b in (("scoped", "serial"), ("events", "scoped"), ("threaded", "serial"),
                           ("threaded", "scoped"), ("threaded", "events"))]
    rng = np.random.default_rng(serving.SEED)
    output = {}
    for key in (*wave.METRICS, "gpu_allocated_extra_bytes", "gpu_reserved_extra_bytes"):
        values = {arm: [r["arms"][arm][key] for r in rows] for arm in ARMS}
        output[key] = {"median": {arm: median(v) for arm, v in values.items()},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                           for a, b in pairs if min(values[b]) > 0}}
    return output


class ScopedReadback:
    """Bind once per admitted wave, with either blocking or pinned event readback."""

    def __init__(self, bank, eager, scope, *, events):
        self.bank, self.eager, self.scope = bank, eager, scope
        self.host = torch.empty(bank.decoder.batch, dtype=torch.long, pin_memory=True) if events else None
        self.ready = torch.cuda.Event() if events else None

    def __call__(self, jobs):
        with self.scope():
            for slot, ids in sorted(jobs, key=lambda job: job[1].shape[1]):
                if ids.shape[1] in self.bank.entries:
                    logits = self.bank(ids, slot)
                else:
                    self.bank._validate(ids, slot)
                    logits = self.eager(ids, slot)
                tokens = logits.argmax(-1)
                if self.host is None:
                    token = tokens.item()
                else:
                    self.host[slot:slot + 1].copy_(tokens, non_blocking=True)
                    self.ready.record(self.bank.caller)
                    self.ready.synchronize()
                    token = self.host[slot].item()
                yield slot, token, logits, 0, perf_counter()


@torch.inference_mode()
def run(args):
    plan, prior = freeze(args)
    if args.plan_only:
        return
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)

    def check_owner(expected_pid=None):
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        current = [entry.pid for entry in processes]
        if len(current) != 1 or (expected_pid is not None and current != [expected_pid]):
            raise RuntimeError(f"The benchmark requires exclusive GPU {args.gpu}; compute PIDs {current}")
        return current[0]

    torch.empty(1, device=device)
    owner = check_owner()

    def checkpoint(name, default):
        return read(args.output, name) if (args.output / f"{name}.json").exists() else default

    expected, desired_cache = read(prior, "baseline"), read(prior, "parity")
    verified = checkpoint("parity", {})
    rows = checkpoint("rounds", [])
    attempts = checkpoint("attempts", [])
    for i, row in enumerate(rows):
        if row["order"] != plan["timing_orders"][i] or set(row["arms"]) != set(ARMS):
            raise ValueError("Saved timing rows fail the frozen complete-round schedule")
    for role, witnesses in verified.items():
        n = sum(map(len, expected[role]))
        for record in witnesses.values():
            if (record["exact_ids"] != n or record["exact_logits"] != n * 100_278
                    or record["cache"] != desired_cache[role]["raw"]["cache"]):
                raise ValueError("Saved proof differs from the intended native output coverage")
    attempts.append({"prior_rounds": len(rows), "prior_proofs": {role: list(v) for role, v in verified.items()}})
    save(args.output / "attempts.json", attempts)

    req = [dict(plan["documents"][key], limit=limit) for key, limit in zip(plan["arrivals"], plan["limits"], strict=True)]
    inputs = [torch.tensor([r["prompt"]], device=device) for r in req]
    counts, models = [], {}
    for role, path in zip(ROLES, (serving.TEACHER, serving.STUDENT), strict=True):
        model = serving.load_checkpoint(path, device)
        models[role] = model
        counts.append(sum(p.numel() for p in model.parameters()))
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("Expected the same exact checkpoints as the prior frozen queue")
    kernel = SharedRMSRoPE(args.rms_binary, device, cooperative=True)
    if not kernel.supported:
        raise ValueError("This comparison requires the exact CTA path on both models")

    with ExitStack() as active:
        active.callback(pynvml.nvmlShutdown)
        services, methods, runtime, setup = {}, {}, {}, {}
        for role, model in models.items():
            active.enter_context(olmo_layer_rope(model))
            dense = role == "teacher"
            decoder = (StaticDecoder(model, serving.BATCH, plan["capacity"], packed=False) if dense
                       else fusion.SameDecode(model, serving.BATCH, plan["capacity"]))
            service = serving.SlotService(decoder, serving.FlashPrefillLayer if dense else _DirectPrefillLayer)
            fused = SharedSlotPrefillRotary(model, kernel, dense=dense)
            start = perf_counter()
            bank = make_bank(service, fused, None, set(plan["graphs"]), 1)
            torch.cuda.synchronize(device)
            setup[role] = {"seconds": perf_counter() - start, "graphs": sorted(bank.entries),
                           "fused_capture_calls": fused.fused_calls, "resident_extra_bytes": fused.resident_extra_bytes,
                           "exclusive_compute_pid": check_owner(owner)}
            if fused.fused_calls != 3 * len(plan["graphs"]) * len(fused.pairs):
                raise ValueError("A graph capture missed its exact epilogue")
            scope = partial(captured_scope, fused)
            methods[role] = {"serial": SerialSlotPrefill(bank, short_first=True),
                             "scoped": ScopedReadback(bank, service.prefill, scope, events=False),
                             "events": ScopedReadback(bank, service.prefill, scope, events=True),
                             "threaded": active.enter_context(ThreadedSlotPrefill(bank, service.prefill, scope))}
            services[role], runtime[role] = service, fused
        save(args.output / "setup.json", setup)

        def measure(arm, audit=None):
            role, mode = arm.split("_")
            method, fused = methods[role][mode], runtime[role]
            before = getattr(method, "counters", {}).copy()
            stream_calls = fused.fused_calls
            torch.cuda.synchronize(device)
            check_owner(owner)
            allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            observed = []

            def tracked(jobs):
                for row in method(jobs):
                    observed.append(row[0])
                    yield row

            result, proof = wave.run_queue(services[role], tracked, req, inputs, audit=audit)
            check_owner(owner)
            graph_prefills = sum(x.shape[1] in plan["graphs"] for x in inputs)
            eager_prefills = len(inputs) - graph_prefills
            if fused.fused_calls - stream_calls != eager_prefills * len(fused.pairs):
                raise ValueError("The measured queue did not use the exact eager and graph paths")
            if result["output_ids"] != expected[role]:
                raise ValueError("Actual delivery changed from the prior exact queue")
            progress = {k: v - before[k] for k, v in getattr(method, "counters", {}).items()}
            if progress and (progress["graph"] != graph_prefills or progress["eager"] != eager_prefills):
                raise ValueError("The staged submissions changed the frozen shape routes")
            result.update(graph_prefills=graph_prefills, eager_prefills=eager_prefills, publish_slots=observed,
                          gpu_allocated_extra_bytes=torch.cuda.max_memory_allocated(device) - allocated,
                          gpu_reserved_extra_bytes=torch.cuda.max_memory_reserved(device) - reserved,
                          worker_progress=progress, exclusive_compute_pid=owner)
            return result, proof

        for role, service in services.items():
            witnesses = verified.setdefault(role, {})
            if all(mode in witnesses for mode in MODES[1:]):
                continue
            audit = DenseCacheAudit if role == "teacher" else fusion.SlotCacheAudit
            memory = {}
            reference = audit(service, req, inputs, memory, verify=False)
            base = measure(f"{role}_serial", reference)
            if reference.counts != desired_cache[role]["raw"]["cache"]:
                raise ValueError("The original program did not touch the same valid K/V as the prior queue")
            for mode in (m for m in MODES[1:] if m not in witnesses):
                saved = dict(memory)
                verifier = audit(service, req, inputs, saved, verify=True)
                candidate = measure(f"{role}_{mode}", verifier)
                n = wave.match(base, candidate)
                if (saved or reference.counts != verifier.counts
                        or any(base[0][k] != candidate[0][k] for k in ("arrival_routes", "publish_slots"))):
                    raise ValueError("Staging changed valid K/V or token publication order")
                witnesses[mode] = {"exact_logits": n, "exact_ids": candidate[0]["delivered"],
                                   "cache": verifier.counts, "publish_slots": candidate[0]["publish_slots"],
                                   "worker_progress": candidate[0]["worker_progress"]}
                save(args.output / "parity.json", verified)
                print(role, mode, "exact", n, witnesses[mode]["worker_progress"], flush=True)

        # Initialize thread-specific cuBLAS handles and pinned readback before timing.
        if len(rows) < len(plan["timing_orders"]):
            for arm in ARMS:
                measure(arm)
        for order in plan["timing_orders"][len(rows):]:
            actual = {arm: measure(arm)[0] for arm in order}
            for role in ROLES:
                reference = actual[f"{role}_serial"]
                for mode in MODES[1:]:
                    observed = actual[f"{role}_{mode}"]
                    if any(reference[k] != observed[k] for k in ("arrival_routes", "publish_slots", "finish_reasons")):
                        raise ValueError("A measured path changed publication or admission order")
            rows.append({"order": order, "arms": actual})
            save(args.output / "rounds.json", rows)
            print(len(rows), {a: [round(r[k], 2) for k in ("first_wave_median_ms", "first_wave_ms", "total_ms")]
                              for a, r in actual.items()}, flush=True)
    save(args.output / "result.json", summary(rows))
    save(args.output / "continuation_ppl.json", read(prior, "continuation_ppl"))
    names = ("protocol.json", "attempts.json", "setup.json", "parity.json", "rounds.json", "result.json",
             "continuation_ppl.json")
    save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                       "pins": {name: sha256(args.output / name) for name in names}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=("pg19", "c4"), required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rms-binary", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
