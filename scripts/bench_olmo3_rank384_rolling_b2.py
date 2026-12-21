"""Compare native-equivalent mixed request delivery on one or two H100 lanes."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_rank384_direct_fold_queue as previous
import bench_olmo3_rank384_projection_transfer as transfer
import bench_olmo3_rank384_short_projection_queue as earlier
import bench_olmo3_rank384_unique_prefill as original
import bench_olmo_paired_parent_real_attention as matched
import numpy as np
import pynvml
import torch
from bench_olmo_vocab_tail_embedded_prefill import cache_sha, parity_trace
from tokenizers import Tokenizer

from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b1_rolling_delivery import RollingOlmo3Request
from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode
from drydistill.olmo3_embedded_prefill_graph import CapturedOlmo3EmbeddedPrefill
from drydistill.olmo3_fused_dynamic_rollout import CapturedOlmo3FusedDynamicDecode
from drydistill.olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary
from drydistill.olmo3_slot_serial_projection import SlotSerialProjectionKernel
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.qwen_vocab_subspace_runtime import without_eos


SOURCE = previous.PREVIOUS.with_name("olmo3_rank384_direct_fold_queue")
DOMAIN_LENGTHS = {"pg19": (191, 487, 1217), "c4": (173, 509, 1183)}
ARRIVALS = (0, 12, 41, 126, 205, 231, 370, 391)
SHAPE_ORDER = (2, 0, 1, 0, 2, 0, 1, 0)
CAPS = (9, 17, 25)
MODES = ("copy_fifo", "arena_fifo", "arena_rolling")
ARMS = tuple(f"{role}_{mode}" for role in ("teacher", "student") for mode in MODES)


def freeze(args):
    pin = args.output / "protocol.json"
    if pin.exists():
        plan = original.read(pin)
        if (plan["domain"], plan["gpu"], len(plan["orders"])) != (args.domain, args.gpu, args.rounds):
            raise ValueError("A frozen run must keep its domain, GPU and order count")
        if any(sha256(Path(p)) != h for p, h in plan["pins"].items()):
            raise ValueError("A source or input of the frozen queue changed")
        return plan
    parent = SOURCE / args.domain
    previous.admitted(parent)
    accepted = original.read(parent / "protocol.json")
    if accepted["quality"]["qualification"] != "pass":
        raise ValueError("The checkpoint must have passed its original quality protocol")
    seen, old_prefixes, history = matched.known_runtime_inputs()
    excluded_rows = list(accepted["queue"])
    for p in (previous.PREVIOUS / args.domain, previous.LONG / f"{args.domain}_projection"):
        proof = original.read(p / "protocol.json")
        excluded_rows.extend(proof.get("queue", []))
        excluded_rows.extend(proof.get("calibration", {}).values())
        if "held" in proof:
            excluded_rows.append(proof["held"])
    seen.update(r["id"] for r in excluded_rows)
    old_windows = {win for r in excluded_rows
                   for win in bounded.windows(r["prompt"] + r.get("continuation", []))}
    provenance = original.cold.earlier.C4_PROVENANCE if args.domain == "c4" else ()
    hosts = {r["id"]: r["canonical_hostname"] for f in provenance for r in original.read(f)}
    used_hosts = {hosts[k] for k in seen if k in hosts}
    excluded_ids, excluded_hosts = sorted(seen), sorted(used_hosts)
    tokenizer_path = Path(accepted["models"]["teacher"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tail_path = original.ROOT.parent / "plan.json"
    tail = set(original.read(tail_path)["selected_ids"])
    data = original.cold.earlier.DATA[args.domain]
    candidates = [json.loads(line) for line in data.read_text().splitlines() if line]
    candidates.sort(key=lambda r: hashlib.sha256(f"rank384-rolling-b2-v1/{args.domain}/{r['id']}".encode()).digest())
    queue = []
    covered_tail = set()
    for arrival, shape in zip(ARRIVALS, SHAPE_ORDER, strict=True):
        n, budget = DOMAIN_LENGTHS[args.domain][shape], CAPS[shape]
        for row in candidates:
            key = row["id"]
            host = hosts.get(key)
            if key in seen or host in used_hosts:
                continue
            raw = tokenizer.encode(row["text"], add_special_tokens=False).ids
            for offset in (0, 64, 128, 192):
                ids = raw[offset:offset + n + budget - 1]
                if len(ids) != n + budget - 1 or tuple(ids[:64]) in old_prefixes:
                    continue
                if not any(t in tail for t in ids[:n]) or (shape not in covered_tail and not any(t in tail for t in ids[n:])):
                    continue
                new = set(bounded.windows(ids))
                if old_windows.isdisjoint(new):
                    queue.append({"id": key, "host": host, "arrival_ms": arrival, "prompt": ids[:n], "budget": budget,
                                  "source_offset": offset, "eager_prefill": shape == 1, "continuation": ids[n:]})
                    seen.add(key)
                    if host is not None:
                        used_hosts.add(host)
                    old_windows.update(new)
                    covered_tail.add(shape)
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Expected another independent ordinary {n}-token document")
    files = [Path(__file__), Path(previous.__file__), Path(earlier.__file__), Path(transfer.__file__),
             Path("src/drydistill/olmo3_b1_rolling_delivery.py"), Path("src/drydistill/olmo3_b2_kv_arena.py"),
             Path("src/drydistill/olmo3_b2_shared_prefix_storage.py"), tokenizer_path, tail_path, data,
             *(parent / f for f in ("protocol.json", "outcome.json")), args.rms, args.parallel, args.serial, *provenance]
    orders = []
    for i in range(args.rounds):
        order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
        orders.append(list(order if (i // len(ARMS)) % 2 == 0 else order[::-1]))
    plan = {"domain": args.domain, "gpu": args.gpu, "queue": queue, "orders": orders,
            "models": accepted["models"], "quality": accepted["quality"], "qualified": accepted["qualified"],
            "excluded_ids": excluded_ids, "excluded_hosts": excluded_hosts,
            "pins": history | {str(p): sha256(p) for p in files},
            "minimum_material_queue_gain_pct": 10,
            "scope": "Eight fresh unpadded requests at fixed open-loop arrivals. Each lane retains native B1 "
                     "arithmetic and a private cache; two lane workers share one set of weights. Report the "
                     "prior native graph+copy FIFO, in-place arena FIFO and rolling arena for each model. "
                     "Delivery is greedy with EOS suppressed and per-shape 9/17/25 caps. Exactness requires "
                     "separate native forced and greedy logits, emitted IDs, all effective prefill/final KV."}
    args.output.mkdir(parents=True, exist_ok=False)
    save(pin, plan)
    return plan


class CopyRequest:
    """The previously qualified whole native decode graph with its usual KV handoff."""

    def __init__(self, weight, seed, budget, scope, embed, pair, attached):
        self.model = weight.model
        self.embed = embed
        self.scope = scope
        self.graph = CapturedOlmo3EmbeddedPrefill(self.model, seed, scope) if attached else None
        if pair is None:
            self.decode = CapturedOlmo3DynamicDecode(self.model, seed, budget - 1)
        else:
            self.decode = CapturedOlmo3FusedDynamicDecode(self.model, seed, budget - 1, pair)
        self.final_cache = self.decode.final_cache
        self.ready_id = torch.empty(1, dtype=torch.long, pin_memory=True)
        self.delivered_tail = torch.empty(budget - 1, dtype=torch.long, pin_memory=True)

    def prefill(self, cpu):
        hidden = self.embed(cpu)
        if self.graph is not None:
            self.graph.hidden.copy_(hidden)
            self.graph.graph.replay()
            return self.graph.output
        with self.scope():
            return self.model(inputs_embeds=hidden, use_cache=True, logits_to_keep=1)

    def replay(self, output, first, suffix):
        return self.decode.replay(output, first, suffix)


@dataclass
class Lane:
    stream: object
    assets: dict
    semaphore: object


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return {"allocated": torch.cuda.memory_allocated(device), "reserved": torch.cuda.memory_reserved(device),
            "physical_used": total - free}


def build_lane(role, weight, docs, plan, args, rms, *, arena):
    device = weight.model.device
    stream = torch.cuda.Stream(device=device)
    assets = {}
    with torch.cuda.stream(stream):
        pair = None
        serial = None
        if role == "teacher":
            dense = SharedSlotPrefillRotary(weight.model, rms, dense=True)
            scope = dense.active
        else:
            pair = CompactOlmo3ShortRankPairs(weight.model)
            compact = Rank8SlotPrefillRotary(weight.model, rms)
            parallel = BoundedSlotProjectionKernel(args.parallel, device, transfer.CAP)
            lengths = {len(q["prompt"]) for q in docs if not q["eager_prefill"]}
            serial = SlotSerialProjectionKernel(args.serial, device, max(lengths))
            choices = {n: v for n, v in plan["qualified"].items() if int(n) in lengths}
            dispatch = earlier.Dispatch(compact, choices, {"parallel": parallel, "serial": serial})
            parallel.reserve(max([0, *(parallel.workspace_elements(n, w.shape[0], p)
                                      for n in lengths for w in dispatch.weights.values()
                                      for kind, p in [dispatch.choices.get((w.data_ptr(), n), (None, None))]
                                      if kind == "parallel")]))
            scope = partial(transfer.active, compact, dispatch)
        for n, budget, eager in sorted({(len(q["prompt"]), q["budget"], q["eager_prefill"]) for q in docs}):
            seed = torch.ones((1, n), device=device, dtype=torch.long)
            if pair is None:
                def embed(cpu):
                    return weight.embedding(matched.prior.common.upload(cpu, device))
            else:
                embed = matched.prior.PairedParentSparsePrefill(weight.embedding, seed.shape)
            if arena:
                assets[n] = RollingOlmo3Request(weight.model, seed, budget, scope, embed,
                                               nullcontext if pair is None else pair.active, attached=not eager)
            else:
                assets[n] = CopyRequest(weight, seed, budget, scope, embed, pair, not eager)
    torch.cuda.synchronize(device)
    return Lane(stream, assets, None if serial is None else serial.workspace)


@dataclass
class Job:
    index: int
    lane: int
    first_event: object
    pref_end: object
    finish_event: object
    start_event: object
    scheduled_ms: float
    first_recorded: bool = False
    enqueued_ms: float = 0.0
    first_ms: float = 0.0
    admitted_ms: float = 0.0
    first_id: int = 0


@torch.inference_mode()
def queue(device, docs, lanes, producer, *, forced=False, proofs=None):
    epoch = torch.cuda.Event(enable_timing=True)
    active = {}
    results = [None] * len(docs)
    next_index = 0
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in docs]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    epoch.record()
    t0 = perf_counter()

    def now():
        return (perf_counter() - t0) * 1e3

    @torch.inference_mode()
    def submit(job, lane, asset, cpu, suffix):
        with torch.cuda.stream(lane.stream):
            job.enqueued_ms = now()
            lane.stream.wait_event(epoch)
            job.start_event.record()
            out = asset.prefill(cpu)
            job.pref_end.record()
            first = without_eos(out.logits, asset.model.config.eos_token_id)
            asset.ready_id.copy_(first.flatten(), non_blocking=True)
            job.first_event.record()
            job.first_recorded = True
            scores, ids = asset.replay(out, first, suffix if forced else None)
            asset.delivered_tail.copy_(ids.flatten(), non_blocking=True)
            job.finish_event.record()
            return out, scores, ids

    while any(r is None for r in results):
        for j, (job, asset, future) in list(active.items()):
            if job.first_recorded and not job.first_ms and job.first_event.query():
                job.first_ms = now()
                job.first_id = int(asset.ready_id[0])
            if not future.done():
                continue
            out, scores, ids = future.result()
            if not job.finish_event.query():
                continue
            if not job.first_ms:
                job.first_ms = now()
                job.first_id = int(asset.ready_id[0])
            finish = now()
            measured = {
                "id": docs[job.index][0]["id"], "slot": job.lane, "arrival_ms": job.scheduled_ms,
                "admitted_ms": job.admitted_ms, "submit_ms": job.enqueued_ms, "first_ms": job.first_ms,
                "finish_ms": finish, "ttft_ms": job.first_ms - job.scheduled_ms,
                "completion_ms": finish - job.scheduled_ms,
                "gpu_start_ms": epoch.elapsed_time(job.start_event),
                "gpu_first_ms": epoch.elapsed_time(job.first_event),
                "gpu_end_ms": epoch.elapsed_time(job.finish_event),
                "prefill_gpu_ms": job.start_event.elapsed_time(job.pref_end),
                "ids": [job.first_id, *asset.delivered_tail.tolist()],
            }
            if proofs is not None:
                q, cpu, _ = docs[job.index]
                got = {"logits": torch.cat((out.logits[None].cpu(), scores.cpu())),
                       "ids": torch.as_tensor(measured["ids"]).reshape(-1, 1, 1),
                       "prefix_cache": cache_sha(out.past_key_values), "final_cache": cache_sha(asset.final_cache),
                       "prefix_length": out.past_key_values.get_seq_length(),
                       "final_length": asset.final_cache.get_seq_length()}
                measured["proof"] = parity_trace(proofs[job.index], got)
                if measured["proof"]["lengths"]["final_length_graph"] != cpu.shape[1] + q["budget"] - 1:
                    raise ValueError("The arena failed to retain all effective K/V")
            results[job.index] = measured
            del active[j]
        for index, lane in enumerate(lanes):
            if index in active or next_index == len(docs):
                continue
            q, cpu, suffix = docs[next_index]
            if q["arrival_ms"] > now():
                break
            asset = lane.assets[cpu.shape[1]]
            job = Job(next_index, index, *events[next_index], q["arrival_ms"], admitted_ms=now())
            active[index] = job, asset, producer.submit(submit, job, lane, asset, cpu, suffix)
            next_index += 1
        if active or next_index < len(docs):
            sleep(0.00005)
    for lane in lanes:
        if lane.semaphore is not None and lane.semaphore.count_nonzero().item():
            raise ValueError("A lane-local serial projection semaphore did not reset")
    overlaps = []
    for i, a in enumerate(results):
        for b in results[:i]:
            overlap = min(a["gpu_end_ms"], b["gpu_end_ms"]) - max(a["gpu_start_ms"], b["gpu_start_ms"])
            if overlap > 0:
                overlaps.append({"ids": [a["id"], b["id"]], "ms": overlap})
    return {"requests": results, "gpu_overlap": overlaps, "wall_ms": max(r["finish_ms"] for r in results),
            "tokens_per_second": 1e3 * sum(len(r["ids"]) for r in results) / max(r["finish_ms"] for r in results),
            "ttft_p50_ms": median(r["ttft_ms"] for r in results),
            "ttft_max_ms": max(r["ttft_ms"] for r in results),
            "completion_p50_ms": median(r["completion_ms"] for r in results),
            "completion_max_ms": max(r["completion_ms"] for r in results),
            "allocated_peak": torch.cuda.max_memory_allocated(device),
            "reserved_peak": torch.cuda.max_memory_reserved(device)}


@torch.inference_mode()
def native(model, prefix, tokens, suffix):
    logits, ids, cache = [], [], None
    for i in range(tokens):
        inp = prefix if i == 0 else ids[-1] if suffix is None else suffix[i - 1]
        out = model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logits.append(out.logits)
        ids.append(without_eos(out.logits, model.config.eos_token_id))
        if i == 0:
            occupied = cache_sha(cache)
    return {"logits": torch.stack(logits).cpu(), "ids": torch.stack(ids).cpu(), "prefix_cache": occupied,
            "final_cache": cache_sha(cache), "prefix_length": prefix.shape[1], "final_length": cache.get_seq_length()}


def summary(rounds):
    rng = np.random.default_rng(serving.SEED)
    pairs = [(f"{r}_{a}", f"{r}_{b}") for r in ("teacher", "student") for a, b in
             (("arena_rolling", "arena_fifo"), ("arena_rolling", "copy_fifo"), ("arena_fifo", "copy_fifo"))]
    pairs.extend(("student_arena_rolling", f"teacher_{m}") for m in MODES)
    result = {}
    for key in ("wall_ms", "tokens_per_second", "ttft_p50_ms", "ttft_max_ms", "completion_p50_ms", "completion_max_ms"):
        series = {arm: [r["arms"][arm][key] for r in rounds] for arm in ARMS}
        result[key] = {"medians": {arm: median(v) for arm, v in series.items()},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(series[a], series[b], strict=True)], rng)
                           for a, b in pairs}}
    return result


@torch.inference_mode()
def run(args):
    plan = freeze(args)
    if args.plan_only:
        return
    done = args.output / "outcome.json"
    if done.exists():
        receipt = original.read(done)
        if not receipt["exact"] or any(sha256(args.output / f) != h for f, h in receipt["pins"].items()):
            raise ValueError("A completed receipt changed")
        return
    device = torch.device(f"cuda:{args.gpu}")
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    processes = partial(pynvml.nvmlDeviceGetComputeRunningProcesses, handle)
    if processes():
        raise RuntimeError("The assigned H100 must be empty before the benchmark creates a context")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.empty(1, device=device)
    owner = tuple(p.pid for p in processes())

    def exclusive():
        if len(owner) != 1 or tuple(p.pid for p in processes()) != owner:
            raise RuntimeError("A timed H100 must have no foreign compute process")

    exclusive()
    rows = original.read(args.output / "rounds.json") if (args.output / "rounds.json").exists() else []
    if any(row["order"] != plan["orders"][i] or set(row["arms"]) != set(ARMS) for i, row in enumerate(rows)):
        raise ValueError("Existing timings are not the complete frozen prefix")
    with ExitStack() as live:
        live.callback(pynvml.nvmlShutdown)
        producer = live.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="rolling-cuda",
                                                        initializer=torch.cuda.set_device, initargs=(device,)))
        weights = {r: transfer.checked_weight(label, plan["models"][r], device)
                   for r, label in (("teacher", "teacher"), ("student", matched.CANDIDATE))}
        for weight in weights.values():
            live.enter_context(olmo_layer_rope(weight.model))
            weight.install(True)
        torch.cuda.synchronize(device)
        rms = SharedRMSRoPE(args.rms, device, cooperative=True)
        docs = [(q, torch.tensor([q["prompt"]], dtype=torch.long, pin_memory=True),
                 torch.tensor(q["continuation"], device=device).reshape(q["budget"] - 1, 1, 1)) for q in plan["queue"]]
        start_mem = memory(device)
        lanes, allocation = {}, {}
        for role, weight in weights.items():
            before = memory(device)
            copy = build_lane(role, weight, plan["queue"], plan, args, rms, arena=False)
            after_copy = memory(device)
            first = build_lane(role, weight, plan["queue"], plan, args, rms, arena=True)
            after_first = memory(device)
            second = build_lane(role, weight, plan["queue"], plan, args, rms, arena=True)
            after_second = memory(device)
            lanes.update({f"{role}_copy_fifo": [copy], f"{role}_arena_fifo": [first],
                          f"{role}_arena_rolling": [first, second]})
            allocation[role] = {name: {k: b[k] - a[k] for k in a} for name, a, b in
                                (("copy_lane", before, after_copy), ("arena_lane_one", after_copy, after_first),
                                 ("arena_lane_two", after_first, after_second))}
            print(args.domain, role, "captured", allocation[role], flush=True)
            exclusive()
        save(args.output / "setup.json", {"before_lanes": start_mem, "after_lanes": memory(device),
                                           "lane_memory_increment": allocation, "owner_pid": owner[0]})
        proof_file = args.output / "parity.json"
        proof_data = original.read(proof_file) if proof_file.exists() else {}
        for role, weight in weights.items():
            for forced in (True, False):
                mode = "forced" if forced else "greedy"
                arm_names = [arm for arm in ARMS if arm.startswith(role + "_")]
                if all(mode in proof_data.get(arm, {}) for arm in arm_names):
                    continue
                print(args.domain, role, mode, "native checkpoint proof", flush=True)
                weight.install(False)
                expected = [native(weight.model, matched.prior.common.upload(cpu, device), q["budget"],
                                   suffix if forced else None) for q, cpu, suffix in docs]
                weight.install(True)
                for arm in arm_names:
                    exclusive()
                    print(args.domain, arm, mode, "graph proof", flush=True)
                    validation = queue(device, docs, lanes[arm], producer, forced=forced, proofs=expected)
                    for r in validation["requests"]:
                        if not r["proof"]["exact"]:
                            save(args.output / "failed_parity.json", {"arm": arm, "mode": mode, "validation": validation})
                            raise ValueError(f"Native BF16 logits, outputs or cache changed at {arm}/{mode}/{r['id']}")
                    proof_data.setdefault(arm, {})[mode] = validation
                save(proof_file, proof_data)
                print(args.domain, role, mode, "exact", flush=True)
        for order in plan["orders"][len(rows):]:
            result = {}
            for arm in order:
                exclusive()
                run = queue(device, docs, lanes[arm], producer)
                if [r["ids"] for r in run["requests"]] != [r["ids"] for r in proof_data[arm]["greedy"]["requests"]]:
                    raise ValueError("An asynchronous delivery changed the native greedy outputs")
                result[arm] = run
                exclusive()
            rows.append({"order": order, "arms": result})
            save(args.output / "rounds.json", rows)
            print(args.domain, len(rows), {k: round(v["wall_ms"], 1) for k, v in result.items()}, flush=True)
    save(args.output / "result.json", summary(rows))
    names = ("protocol.json", "setup.json", "parity.json", "rounds.json", "result.json")
    save(done, {"exact": True, "pins": {f: sha256(args.output / f) for f in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(DOMAIN_LENGTHS), required=True)
    parser.add_argument("--gpu", choices=(6, 7), type=int, required=True)
    parser.add_argument("--rounds", default=6, type=int)
    for key in ("output", "parallel", "serial", "rms"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    run(parser.parse_args())
