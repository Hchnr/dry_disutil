"""Compare exact full-prompt cache capacity for equally optimized OLMo 3 runtimes."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_wave as wave
import numpy as np
import torch
from bench_olmo3_slot_prefill_matched_dense import DenseCacheAudit
from bench_olmo3_slot_shared_rms_rope import make_bank
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_exact_prompt_cache import ExactSlotPromptCache, Prompt
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

DATA = {"pg19": serving.DATA["pg19"], "c4": bounded.DATA["c4"]}
HOT = {"pg19": (326, 365, 391, 343, 379, 351, 368), "c4": (303, 338, 390, 323, 376, 318, 363)}
COLD = {"pg19": (379, 420, 521, 2171, 287, 381, 462), "c4": (376, 448, 607, 2219, 331, 412, 483)}
REQUESTS = ("h3", "c0", "h6", "h5", "c1", "h4", "c2", "h2", "h6", "c3", "h3", "c4", "h2", "c5", "h4", "c6")
LIMITS = (29, 17, 37, 53, 24, 43, 31, 59, 22, 41, 33, 20, 51, 26, 36, 46)
BUDGETS = (0, 640, 1024, 2048)
ARMS = tuple(f"{role}_{n}" for n in BUDGETS for role in ("teacher", "student"))
PREVIOUS = Path("reports/query_compact/olmo3_shared_rms_rope")
C4_PROVENANCE = (Path("data/query_c4_host_holdout/provenance.json"),
                 Path("data/olmo3_reserved_c4_hosts/provenance.json"))


def freeze(args):
    prior = PREVIOUS / args.domain
    previous = json.loads((prior / "protocol.json").read_text())
    outcome = json.loads((prior / "outcome.json").read_text())
    if not outcome["exact"] or any(sha256(prior / f) != h for f, h in outcome["pins"].items()):
        raise ValueError("The prior synthetic graph experiment changed")
    prior_original = Path("reports/query_compact/olmo3_slot_projection_dispatch") / args.domain / "protocol.json"
    older = json.loads(prior_original.read_text())
    excluded = [*previous["requests"], *previous["qualification"], *older["requests"], *older.get("qualification", [])]
    seen_ids = {row["id"] for row in excluded} | set(previous["prior_runtime_documents_excluded"])
    seen_pieces = {piece for row in excluded for piece in bounded.windows(row["prompt"] + row["continuation"])}
    hosts = ({row["id"]: row["canonical_hostname"] for path in C4_PROVENANCE for row in json.loads(path.read_text())}
             if args.domain == "c4" else {})
    excluded_hosts = {hosts[k] for k in seen_ids if k in hosts}
    seen_hosts = set(excluded_hosts)
    tokenizer_file = serving.TEACHER / "tokenizer.json"
    if sha256(tokenizer_file) != sha256(serving.STUDENT / "tokenizer.json"):
        raise ValueError("The tested checkpoint must keep the teacher's tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    rows = [json.loads(line) for line in DATA[args.domain].read_text().splitlines() if line]
    rows.sort(key=lambda r: hashlib.sha256(f"exact-cache-v1/{args.domain}/{r['id']}".encode()).digest())
    remaining = [(r["id"], tokenizer.encode(r["text"], add_special_tokens=False).ids) for r in rows if r["id"] not in seen_ids]
    sizes = {f"{kind}{i}": n for kind, lengths in (("h", HOT[args.domain]), ("c", COLD[args.domain]))
             for i, n in enumerate(lengths)}
    selected = {}
    for k, length in sorted(sizes.items(), key=lambda x: (-x[1], x[0])):
        end = length + serving.TARGET
        for i, (name, ids) in enumerate(remaining):
            host = hosts.get(name)
            if len(ids) < end or (host is not None and host in seen_hosts):
                continue
            pieces = set(bounded.windows(ids[:end]))
            if not pieces.isdisjoint(seen_pieces):
                continue
            row = {"id": name, "prompt": ids[:length], "continuation": ids[length:end]}
            if host is not None:
                seen_hosts.add(host)
                row["host"] = host
            seen_pieces.update(pieces)
            selected[k] = row
            remaining.pop(i)
            break
        else:
            raise ValueError(f"No independent document available for {k} at {length}")
    paths = [Path(__file__), Path(wave.__file__), prior / "outcome.json", prior / "protocol.json", prior_original,
             DATA[args.domain], tokenizer_file, serving.STUDENT / "mapping.json", args.rms_binary,
             Path("src/drydistill/olmo3_exact_prompt_cache.py"), Path("src/drydistill/olmo3_slot_shared_rms_rope.py")]
    if args.domain == "c4":
        paths += C4_PROVENANCE
    plan = {"domain": args.domain, "device": args.gpu, "documents": selected, "historical_requests": [f"h{i}" for i in range(7)],
            "arrivals": list(REQUESTS), "limits": list(LIMITS), "budget_mib": list(BUDGETS),
            "graph_lengths": list(HOT[args.domain]), "capacity": ((max(sizes.values()) + max(LIMITS) + 63) // 64) * 64,
            "previous_documents_excluded": sorted(seen_ids), "previous_c4_hosts_excluded": sorted(excluded_hosts),
            "timing_orders": [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)],
            "sha256": {str(path): sha256(path) for path in paths},
            "scope": "Both models use exact CTA RMS/RoPE, shape graphs primed with synthetic IDs, identical warmed "
                     "history and LRU byte budgets. Independent actual documents are disjoint from prior serving, "
                     "and no compared 64-token window recurs across documents. Keep fixed FIFO slot assignment; "
                     "publish resident hits first within admissions and then shortest misses. Repeated requests have "
                     "variable generation limits. Cache budget includes KV, first logits and entry device offsets."}
    path = args.output / "protocol.json"
    if args.resume:
        if json.loads(path.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Resume requires the same frozen program, budgets, and exact documents")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save(path, plan)
    return plan


def summarize(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = [(f"student_{n}", f"teacher_{n}") for n in BUDGETS]
    pairs += [(f"{role}_{n}", f"{role}_0") for role in ("teacher", "student") for n in BUDGETS[1:]]
    timing = {}
    for key in (*wave.METRICS, "cache_warm_ms", "hits", "first_wave_hits", "cache_before_bytes", "cache_high_water_bytes"):
        v = {arm: [row["arms"][arm][key] for row in rows] for arm in ARMS}
        timing[key] = {"median": {arm: median(items) for arm, items in v.items()},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(v[a], v[b], strict=True)], rng)
                           for a, b in pairs if min(v[b]) > 0}}
    return timing


def quality(teacher, student, docs, device):
    a = np.asarray(serving.quality(teacher, docs, device))
    b = np.asarray(serving.quality(student, docs, device))
    sizes = np.array([len(row["continuation"]) for row in docs])
    rng = np.random.default_rng(serving.SEED)
    batch = rng.integers(len(a), size=(10000, len(a)))
    interval = np.quantile(100 * np.expm1((b[batch] - a[batch]).sum(axis=1) / sizes[batch].sum(axis=1)), [0.025, 0.975])
    return {"teacher_ppl": float(np.exp(a.sum() / sizes.sum())), "student_ppl": float(np.exp(b.sum() / sizes.sum())),
            "student_vs_teacher_pct": float(100 * np.expm1((b - a).sum() / sizes.sum())),
            "document_cluster_ci95_pct": interval.tolist(), "passes_two_percent_upper_bound": bool(interval[1] <= 2),
            "documents": len(docs), "targets": int(sizes.sum())}


@torch.inference_mode()
def run(args):
    plan = freeze(args)

    def read(name, default):
        path = args.output / name
        return json.loads(path.read_text()) if path.exists() else default

    expected = read("baseline.json", {})
    verified = read("parity.json", {})
    rows = read("rounds.json", [])
    attempts = read("attempts.json", [])
    attempts.append({"previous_complete_rounds": len(rows),
                     "previous_budgets_verified": {k: sorted(v) for k, v in verified.items()}})
    save(args.output / "attempts.json", attempts)
    for i, row in enumerate(rows):
        if row["order"] != plan["timing_orders"][i] or set(row["arms"]) != set(ARMS):
            raise ValueError("Existing timing rows are not a complete prefix of the frozen plan")
    for role, witnesses in verified.items():
        delivered = sum(map(len, expected[role]))
        for record in witnesses.values():
            if (record["exact_ids"] != delivered or record["exact_logits"] != delivered * 100_278
                    or any(x["rows"] != len(plan["arrivals"]) for x in record["cache"].values())):
                raise ValueError("Saved parity records no longer match the completed verification scope")
    if args.resume:
        print("Resuming", len(rows), "rounds", {k: list(v) for k, v in verified.items()}, flush=True)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    docs = plan["documents"]
    prompts = {k: Prompt.upload(row["prompt"], device) for k, row in docs.items()}
    bindings = {id(p.ids): (k, p) for k, p in prompts.items()}
    requests = [dict(docs[k], limit=n) for k, n in zip(plan["arrivals"], plan["limits"], strict=True)]
    inputs = [prompts[k].ids for k in plan["arrivals"]]
    teacher = serving.load_checkpoint(serving.TEACHER, device)
    student = serving.load_checkpoint(serving.STUDENT, device)
    counts = [sum(p.numel() for p in m.parameters()) for m in (teacher, student)]
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("The qualified teacher/student did not load")
    kernel = SharedRMSRoPE(args.rms_binary, device, cooperative=True)
    if not kernel.supported:
        raise ValueError("The exact Hopper epilogue must be enabled for both models")

    with ExitStack() as live:
        for model in (teacher, student):
            live.enter_context(olmo_layer_rope(model))
        d = StaticDecoder(teacher, serving.BATCH, plan["capacity"], packed=False)
        s = fusion.SameDecode(student, serving.BATCH, plan["capacity"])
        services = {"teacher": serving.SlotService(d, serving.FlashPrefillLayer),
                    "student": serving.SlotService(s, _DirectPrefillLayer)}
        banks = {}
        for role, service in services.items():
            runtime = SharedSlotPrefillRotary(service.model, kernel, dense=role == "teacher")
            banks[role] = make_bank(service, runtime, None, set(plan["graph_lengths"]), 1)
            if runtime.fused_calls != 3 * len(plan["graph_lengths"]) * len(runtime.pairs):
                raise ValueError("The synthetic graph bank missed the enabled RMS path")

        def measure(arm, audit=None):
            role, raw_budget = arm.split("_")
            budget = int(raw_budget) * 2**20
            service = services[role]
            bank = banks[role]
            cache = ExactSlotPromptCache(service.decoder, bank, budget) if budget else None
            resident, warm, before = [], 0.0, 0
            routes = []
            if cache is not None:
                torch.cuda.synchronize(device)
                start = perf_counter()
                for key in plan["historical_requests"]:
                    cache(prompts[key], 0).argmax(-1).item()
                warm = 1e3 * (perf_counter() - start)
                resident = [k for k in plan["historical_requests"] if prompts[k] in cache]
                before = cache.resident_bytes
            evictions = cache.evictions if cache is not None else 0

            def prefill(jobs):
                def priority(job):
                    _, ids = job
                    hit = cache is not None and bindings[id(ids)][1] in cache
                    return not hit, ids.shape[1]

                for slot, ids in sorted(jobs, key=priority):
                    label, prompt = bindings[id(ids)]
                    attempt = cache is not None and prompt in cache
                    logits = cache(prompt, slot) if cache is not None else bank(ids, slot)
                    token = logits.argmax(-1).item()
                    routes.append({"key": label, "hit": attempt,
                                   "graph_miss": not attempt and ids.shape[1] in bank.entries})
                    yield slot, token, logits, 0, perf_counter()

            row, proof = wave.run_queue(service, prefill, requests, inputs, audit=audit)
            hits = sum(r["hit"] for r in routes)
            if cache is not None and (hits != cache.hits or cache.high_water_bytes > budget):
                raise ValueError("The cache exceeded its exact hit accounting or byte budget")
            row.update(hits=hits, first_wave_hits=sum(r["hit"] for r in routes[:serving.BATCH]),
                       graph_misses=sum(r["graph_miss"] for r in routes), cache_routes=routes, cache_warm_ms=warm,
                       cache_before_bytes=before, cache_resident_before=resident,
                       cache_high_water_bytes=cache.high_water_bytes if cache is not None else 0,
                       cache_queue_evictions=cache.evictions - evictions if cache is not None else 0,
                       cache_budget_bytes=budget)
            return row, proof

        for role, service in services.items():
            witnesses = verified.setdefault(role, {})
            if role in expected and all(str(n) in witnesses for n in BUDGETS[1:]):
                continue
            memory = {}
            audit = DenseCacheAudit if role == "teacher" else fusion.SlotCacheAudit
            old = audit(service, requests, inputs, memory, verify=False)
            original = measure(f"{role}_0", old)
            if role in expected and expected[role] != original[0]["output_ids"]:
                raise ValueError("Resuming changed the original path's actual output IDs")
            expected[role] = original[0]["output_ids"]
            save(args.output / "baseline.json", expected)
            for budget in BUDGETS[1:]:
                if str(budget) in witnesses:
                    continue
                saved = dict(memory)
                verifier = audit(service, requests, inputs, saved, verify=True)
                candidate = measure(f"{role}_{budget}", verifier)
                logits = wave.match(original, candidate)
                if saved or old.counts != verifier.counts or original[0]["arrival_routes"] != candidate[0]["arrival_routes"]:
                    raise ValueError("Cache reuse changed a slot, visible KV, or cache coverage")
                witnesses[str(budget)] = {"exact_logits": logits, "exact_ids": candidate[0]["delivered"],
                                           "cache": verifier.counts, "first_wave_hits": candidate[0]["first_wave_hits"],
                                           "hits": candidate[0]["hits"]}
                save(args.output / "parity.json", verified)
                print(role, budget, "exact full logits, IDs and KV", logits, candidate[0]["hits"], flush=True)

        if rows and len(rows) < len(plan["timing_orders"]):
            for arm in ARMS:
                warm, _ = measure(arm)
                if warm["output_ids"] != expected[arm.split("_")[0]] or warm["cache_routes"] != rows[0]["arms"][arm]["cache_routes"]:
                    raise ValueError("The resumed warmup changed delivery or the cache route")
        for order in plan["timing_orders"][len(rows):]:
            arms = {}
            for arm in order:
                record, _ = measure(arm)
                if record["output_ids"] != expected[arm.split("_")[0]]:
                    raise ValueError("A timed cache path changed the actual generated IDs")
                arms[arm] = record
            rows.append({"order": order, "arms": arms})
            save(args.output / "rounds.json", rows)
            print(len(rows), {k: [round(v["first_wave_median_ms"], 2), v["first_wave_hits"], v["hits"]]
                              for k, v in arms.items()}, flush=True)
        save(args.output / "result.json", summarize(rows))
    scores = quality(teacher, student, list(docs.values()), device)
    save(args.output / "continuation_ppl.json", scores)
    names = ("protocol.json", "parity.json", "baseline.json", "attempts.json", "rounds.json", "result.json",
             "continuation_ppl.json")
    save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                       "pins": {k: sha256(args.output / k) for k in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(DATA), required=True)
    parser.add_argument("--rms-binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
