"""Measure recurrence admission and losslessly packed full-prompt caches."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_prompt_cache_budget as earlier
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
from drydistill.olmo3_lossless_prompt_cache import LosslessSlotPromptCache, RecurringSlotPrompts, _PackedEntry
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

REFERENCE = Path("reports/query_compact/olmo3_exact_prompt_cache")
GRAPH_REFERENCE = Path("reports/query_compact/olmo3_shared_rms_rope")
BUDGET = 640 * 2**20
MODES = ("off", "raw", "guard", "packed")
ARMS = tuple(f"{role}_{mode}" for mode in MODES for role in ("teacher", "student"))
UNIQUE = {"pg19": (328, 365, 397, 343, 404, 410, 368, 379, 512, 2377, 287, 326, 534, 351, 471, 592),
          "c4": (300, 338, 406, 322, 376, 438, 363, 451, 527, 2307, 319, 303, 493, 318, 479, 620)}


def unique_docs(domain, previous, older):
    tokenizer = Tokenizer.from_file(str(serving.TEACHER / "tokenizer.json"))
    known = [*previous["documents"].values(), *older["requests"], *older["qualification"]]
    seen = {r["id"] for r in known} | set(previous["previous_documents_excluded"])
    windows = {piece for r in known for piece in bounded.windows(r["prompt"] + r["continuation"])}
    hosts = ({r["id"]: r["canonical_hostname"] for path in earlier.C4_PROVENANCE for r in json.loads(path.read_text())}
             if domain == "c4" else {})
    host_excluded = {hosts[k] for k in seen if k in hosts} | set(previous["previous_c4_hosts_excluded"])
    host_seen = set(host_excluded)
    source = [json.loads(s) for s in earlier.DATA[domain].read_text().splitlines() if s]
    source.sort(key=lambda r: hashlib.sha256(f"cold-unique-v1/{domain}/{r['id']}".encode()).digest())
    pool = [(r["id"], tokenizer.encode(r["text"], add_special_tokens=False).ids) for r in source if r["id"] not in seen]
    selected = {}
    for index, n in sorted(enumerate(UNIQUE[domain]), key=lambda x: (-x[1], x[0])):
        stop = n + serving.TARGET
        for i, (identity, tokens) in enumerate(pool):
            host = hosts.get(identity)
            if len(tokens) < stop or (host is not None and host in host_seen):
                continue
            current = set(bounded.windows(tokens[:stop]))
            if not windows.isdisjoint(current):
                continue
            info = {"id": identity, "prompt": tokens[:n], "continuation": tokens[n:stop]}
            if host is not None:
                info["host"] = host
                host_seen.add(host)
            windows.update(current)
            selected[f"u{index}"] = info
            pool.pop(i)
            break
        else:
            raise ValueError(f"No disjoint held-out document for {n} ordinary tokens")
    return selected, sorted(seen), sorted(host_excluded)


def freeze(args):
    prior = REFERENCE / args.domain
    receipt = json.loads((prior / "outcome.json").read_text())
    if not receipt["exact"] or any(sha256(prior / name) != value for name, value in receipt["pins"].items()):
        raise ValueError("A prior exact serving artifact changed")
    previous = json.loads((prior / "protocol.json").read_text())
    old_path = GRAPH_REFERENCE / args.domain / "protocol.json"
    old = json.loads(old_path.read_text())
    if args.panel == "unique":
        novel, excluded, excluded_hosts = unique_docs(args.domain, previous, old)
        arrivals = [f"u{i}" for i in range(16)]
    else:
        novel, excluded, excluded_hosts = {}, [], []
        arrivals = previous["arrivals"]
    documents = previous["documents"] | novel
    capacity = ((max(len(doc["prompt"]) for doc in documents.values()) + max(previous["limits"]) + 63) // 64) * 64
    sources = [Path(__file__), Path(wave.__file__), Path(earlier.__file__), args.rms_binary, old_path,
               prior / "protocol.json", prior / "outcome.json", earlier.DATA[args.domain],
               serving.TEACHER / "tokenizer.json", serving.STUDENT / "mapping.json",
               Path("src/drydistill/olmo3_exact_prompt_cache.py"), Path("src/drydistill/olmo3_lossless_prompt_cache.py")]
    if args.domain == "c4":
        sources.extend(earlier.C4_PROVENANCE)
    plan = {"domain": args.domain, "panel": args.panel, "device": args.gpu, "capacity": capacity,
            "documents": documents, "historical_requests": previous["historical_requests"], "arrivals": arrivals,
            "limits": previous["limits"], "graphs": previous["graph_lengths"], "budget_bytes": BUDGET,
            "previous_documents_excluded": excluded, "previous_hosts_excluded": excluded_hosts,
            "timing_orders": [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)],
            "sha256": {str(source): sha256(source) for source in sources},
            "scope": "Same full CTA epilogue and synthetic shape graphs in all arms, equal warmed prompt budgets "
                     "and FIFO slot assignment. Publish cache hits first among the same newly admitted "
                     "rows, then shortest remaining prompts. Keep all first appearances out of output storage in "
                     "recurrence arms. Packed variant preserves every BF16 bit, including raw exponent outlier blocks. "
                     "The unique panel has no overlap with historical or repeated prompt content."}
    path = args.output / "protocol.json"
    if args.resume:
        if json.loads(path.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Resume requires precisely the original executable, prompts and sampling settings")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save(path, plan)
    return plan


def summarize(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = [(f"student_{mode}", f"teacher_{teacher_mode}") for mode in MODES for teacher_mode in MODES]
    pairs += [(f"{role}_{a}", f"{role}_{b}") for role in ("student", "teacher")
              for a, b in (("guard", "raw"), ("packed", "raw"), ("packed", "guard"), ("guard", "off"))]
    keys = (*wave.METRICS, "history_ms", "first_wave_hits", "cache_hits", "known_bytes", "peak_bytes", "cold_bypasses")
    output = {}
    for key in keys:
        values = {arm: [row["arms"][arm][key] for row in rows] for arm in ARMS}
        output[key] = {"median": {arm: median(v) for arm, v in values.items()},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                           for a, b in pairs if min(values[b]) > 0}}
    return output


@torch.inference_mode()
def run(args):
    plan = freeze(args)
    if args.plan_only:
        return

    def read(name, default):
        path = args.output / name
        return json.loads(path.read_text()) if path.exists() else default

    rows = read("rounds.json", [])
    expected = read("baseline.json", {})
    verified = read("parity.json", {})
    attempts = read("attempts.json", [])
    for i, row in enumerate(rows):
        if row["order"] != plan["timing_orders"][i] or set(row["arms"]) != set(ARMS):
            raise ValueError("Existing rows do not follow the frozen paired scope")
    for role, witnesses in verified.items():
        delivered = sum(map(len, expected[role]))
        if any(w["exact_ids"] != delivered or w["exact_logits"] != delivered * 100_278
               or any(block["rows"] != len(plan["arrivals"]) for block in w["cache"].values())
               for w in witnesses.values()):
            raise ValueError("Existing proofs do not cover the frozen tokens and cache rows")
    attempts.append({"previous_rounds": len(rows), "previous_parity": {key: list(v) for key, v in verified.items()}})
    save(args.output / "attempts.json", attempts)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    kernel = SharedRMSRoPE(args.rms_binary, device, cooperative=True)
    if not kernel.supported:
        raise ValueError("Both roles require the tested H100 exact epilogue")
    teacher = serving.load_checkpoint(serving.TEACHER, device)
    student = serving.load_checkpoint(serving.STUDENT, device)
    counts = [sum(p.numel() for p in m.parameters()) for m in (teacher, student)]
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("The prior qualified teacher/student did not load")
    docs = plan["documents"]
    prompts = {key: Prompt.upload(row["prompt"], device) for key, row in docs.items()}
    binding = {id(p.ids): (key, p) for key, p in prompts.items()}
    requests = [dict(docs[key], limit=limit) for key, limit in zip(plan["arrivals"], plan["limits"], strict=True)]
    inputs = [prompts[key].ids for key in plan["arrivals"]]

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
            banks[role] = make_bank(service, runtime, None, set(plan["graphs"]), 1)
            if runtime.fused_calls != 3 * len(plan["graphs"]) * len(runtime.pairs):
                raise ValueError("The frozen graphs missed a layer of the matched exact epilogue")

        def measure(arm, audit=None):
            role, mode = arm.split("_")
            service, bank = services[role], banks[role]
            raw = None
            policy = None
            known = []
            known_entries = {}
            before, warm, packed_history = 0, 0.0, 0
            if mode != "off":
                cls = LosslessSlotPromptCache if mode == "packed" else ExactSlotPromptCache
                raw = cls(service.decoder, bank, BUDGET)
                policy = RecurringSlotPrompts(raw) if mode in ("guard", "packed") else raw
                torch.cuda.synchronize(device)
                start = perf_counter()
                for key in plan["historical_requests"]:
                    logits = (raw(prompts[key], 0) if mode == "raw"
                              else policy(prompts[key], 0, historical=True))
                    logits.argmax(-1).item()
                warm = 1e3 * (perf_counter() - start)
                before = raw.resident_bytes
                known = [k for k in plan["historical_requests"] if prompts[k] in raw]
                packed_history = sum(isinstance(v, _PackedEntry) for v in raw.entries.values())
                for key in known:
                    item = raw.entries[prompts[key].tokens]
                    known_entries[key] = {"nbytes": item.nbytes, "payload_bytes": item.arena.nbytes,
                                          "packed": isinstance(item, _PackedEntry)}

            routes = []

            def prefill(jobs):
                def sort_key(job):
                    _, ids = job
                    hit = policy is not None and binding[id(ids)][1] in policy
                    return not hit, ids.shape[1]

                for slot, ids in sorted(jobs, key=sort_key):
                    key, prompt = binding[id(ids)]
                    hit = policy is not None and prompt in policy
                    logits = bank(ids, slot) if policy is None else policy(prompt, slot)
                    token = logits.argmax(-1).item()
                    routes.append([key, hit, not hit and ids.shape[1] in bank.entries])
                    yield slot, token, logits, 0, perf_counter()

            record, proof = wave.run_queue(service, prefill, requests, inputs, audit=audit)
            hits = sum(r[1] for r in routes)
            if raw is not None and (raw.hits != hits or raw.high_water_bytes > BUDGET):
                raise ValueError("The exact cached payload exceeded its budget or measured hits")
            record.update(cache_hits=hits, first_wave_hits=sum(r[1] for r in routes[:serving.BATCH]), routes=routes,
                          history_ms=warm, known_bytes=before, peak_bytes=0 if raw is None else raw.high_water_bytes,
                          warm_residents=known, warm_entries=known_entries, packed_history_entries=packed_history,
                          cold_bypasses=getattr(policy, "bypasses", 0))
            return record, proof

        for role, service in services.items():
            proofs = verified.setdefault(role, {})
            if role in expected and all(mode in proofs for mode in MODES[1:]):
                continue
            audit = DenseCacheAudit if role == "teacher" else fusion.SlotCacheAudit
            memory = {}
            original = audit(service, requests, inputs, memory, verify=False)
            base = measure(f"{role}_off", original)
            if role in expected and expected[role] != base[0]["output_ids"]:
                raise ValueError("Resuming changed the expected native output")
            expected[role] = base[0]["output_ids"]
            save(args.output / "baseline.json", expected)
            for mode in MODES[1:]:
                if mode in proofs:
                    continue
                saved = dict(memory)
                verifier = audit(service, requests, inputs, saved, verify=True)
                candidate = measure(f"{role}_{mode}", verifier)
                count = wave.match(base, candidate)
                if saved or original.counts != verifier.counts or base[0]["arrival_routes"] != candidate[0]["arrival_routes"]:
                    raise ValueError("Admission or compression changed valid KV or slot routing")
                proofs[mode] = {"exact_logits": count, "exact_ids": candidate[0]["delivered"],
                                "cache": verifier.counts, "warm_residents": candidate[0]["warm_residents"],
                                "known_bytes": candidate[0]["known_bytes"], "cold_bypasses": candidate[0]["cold_bypasses"],
                                "packed_history_entries": candidate[0]["packed_history_entries"],
                                "first_wave_hits": candidate[0]["first_wave_hits"]}
                save(args.output / "parity.json", verified)
                print(role, mode, "exact logits and KV", count, proofs[mode]["first_wave_hits"], flush=True)

        if rows and len(rows) < len(plan["timing_orders"]):
            for arm in ARMS:
                warm, _ = measure(arm)
                if warm["output_ids"] != expected[arm.split("_")[0]] or warm["routes"] != rows[0]["arms"][arm]["routes"]:
                    raise ValueError("The warm resume differs from the archived request path")
        for order in plan["timing_orders"][len(rows):]:
            arms = {}
            for arm in order:
                result, _ = measure(arm)
                if result["output_ids"] != expected[arm.split("_")[0]]:
                    raise ValueError("A measured mode changed actual token delivery")
                arms[arm] = result
            rows.append({"order": order, "arms": arms})
            save(args.output / "rounds.json", rows)
            print(len(rows), {a: [round(r["first_wave_ms"], 2), r["first_wave_hits"], r["cold_bypasses"]]
                             for a, r in arms.items()}, flush=True)
        save(args.output / "result.json", summarize(rows))

    if args.panel == "unique":
        scores = earlier.quality(teacher, student, [docs[key] for key in plan["arrivals"]], device)
    else:
        source = REFERENCE / args.domain / "continuation_ppl.json"
        scores = json.loads(source.read_text()) | {"previous_native_ppl_sha256": sha256(source)}
    save(args.output / "continuation_ppl.json", scores)
    names = ("protocol.json", "baseline.json", "attempts.json", "parity.json", "rounds.json", "result.json",
             "continuation_ppl.json")
    save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                       "pins": {name: sha256(args.output / name) for name in names}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--domain", choices=tuple(earlier.DATA), required=True)
    p.add_argument("--panel", choices=("repeat", "unique"), required=True)
    p.add_argument("--rms-binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
