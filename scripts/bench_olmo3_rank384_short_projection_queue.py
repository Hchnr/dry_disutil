"""Run short and medium rank-384 B1 queues with exact serial and parallel projection selection."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_rank384_projection_transfer as transfer
import bench_olmo3_rank384_unique_prefill as original
import bench_olmo3_slot_projection_dispatch as registry
import bench_olmo_paired_parent_real_attention as matched
import numpy as np
import pynvml
import torch
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, trace
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary
from drydistill.olmo3_slot_projection_dispatch import ProjectionPlan
from drydistill.olmo3_slot_serial_projection import SlotSerialProjectionKernel
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope

PRIOR = Path("reports/query_compact/olmo3_rank384_unique_prefill")
LENGTHS = {"pg19": ((191, 386, 777), 517), "c4": ((173, 401, 707), 529)}
ARMS = ("teacher_cta", "student_native", "student_parallel", "student_adaptive")
KEYS = ("queue_wall_ms", "service_sum_ms", "ttft_sum_ms", "ttft_median_ms", "last_request_ttft_ms")


def freeze(args):
    receipt_path = args.output / "protocol.json"
    if receipt_path.exists():
        plan = original.read(receipt_path)
        if (plan["domain"] != args.domain or plan["gpu"] != args.gpu or len(plan["timing_orders"]) != args.rounds
                or any(str(f) not in plan["pins"] for f in (args.binary, args.serial_binary, args.rms_binary))
                or any(sha256(Path(p)) != digest for p, digest in plan["pins"].items())):
            raise ValueError("Resume requires the same frozen geometry, binaries, prompts and control order")
        return plan
    parent = PRIOR / args.domain
    locked = original.read(parent / "protocol.json")
    outcome = original.read(parent / "outcome.json")
    if (not outcome["exact"] or sha256(parent / "protocol.json") != outcome["protocol_sha256"]
            or locked["quality"]["qualification"] != "pass"):
        raise ValueError("Expected the original-utility-qualified physical student")
    prior = Path("reports/query_compact/olmo3_lossless_prompt_cache") / f"{args.domain}_unique/protocol.json"
    burst = original.read(prior)
    sorted_previous = list(locked["cases"].values()) + list(burst["documents"].values())
    tested, prior_prefixes, source_pins = matched.known_runtime_inputs()
    tested |= {row["id"] for row in sorted_previous} | set(burst["previous_documents_excluded"])
    windows = set().union(*(bounded.windows(r["prompt"] + r["continuation"]) for r in sorted_previous))
    original_excluded = sorted(tested)
    provenances = original.cold.earlier.C4_PROVENANCE if args.domain == "c4" else ()
    hosts = {r["id"]: r["canonical_hostname"] for path in provenances for r in original.read(path)}
    blocked = set(burst["previous_hosts_excluded"]) | {hosts[key] for key in tested if key in hosts}
    original_hosts = sorted(blocked)
    tokenizer_path = Path(locked["models"]["teacher"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    selection_path = original.ROOT.parent / "plan.json"
    tail_ids = set(original.read(selection_path)["selected_ids"])
    source = original.cold.earlier.DATA[args.domain]
    pool = [json.loads(line) for line in source.read_text().splitlines() if line]
    pool.sort(key=lambda r: hashlib.sha256(f"rank384-short-queue-v1/{args.domain}/{r['id']}".encode()).digest())

    def choose(n):
        for row in pool:
            identity = row["id"]
            host = hosts.get(identity)
            if identity in tested or (host is not None and host in blocked):
                continue
            ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:n + original.STEPS - 1]
            if len(ids) != n + original.STEPS - 1 or tuple(ids[:64]) in prior_prefixes:
                continue
            if not any(x in tail_ids for x in ids[:n]) or not any(x in tail_ids for x in ids[n:]):
                continue
            own_windows = set(bounded.windows(ids))
            if windows.isdisjoint(own_windows):
                tested.add(identity)
                windows.update(own_windows)
                blocked.add(host)
                return {"id": identity, "host": host, "prompt": ids[:n], "continuation": ids[n:],
                        "tail_rows": sum(x in tail_ids for x in ids[:n])}
        raise ValueError(f"Could not locate a disjoint natural {n}-token document")

    lengths, fallback = LENGTHS[args.domain]
    calibration = {str(n): choose(n) for n in sorted(lengths, reverse=True)}
    queue = [choose(n) for n in (lengths[0], lengths[2], lengths[1], fallback, lengths[1], lengths[0], lengths[2])]
    paths = (Path(__file__), Path(original.__file__), Path(transfer.__file__), Path(registry.__file__),
             Path("src/drydistill/olmo3_slot_serial_projection.py"), Path("scripts/olmo3_slot_serial_projection.cu"),
             parent / "protocol.json", parent / "outcome.json", prior, tokenizer_path, source, selection_path,
             args.binary, args.serial_binary, args.rms_binary, *provenances)
    plan = {"domain": args.domain, "gpu": args.gpu, "models": locked["models"], "quality": locked["quality"],
            "registered_lengths": list(lengths), "fallback_length": fallback, "calibration": calibration, "queue": queue,
            "known_source_ids_excluded": original_excluded, "known_hosts_excluded": original_hosts,
            "steps": original.STEPS, "parallel_workspace_bytes": transfer.CAP,
            "timing_orders": [list(ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]) for i in range(args.rounds)],
            "pins": source_pins | {str(f): sha256(f) for f in paths},
            "scope": "Sequential mixed B1 queue with distinct live prompts, same synthetic shape priming, CTA "
                     "RMS/RoPE, original native-mask SDPA and decode graphs. Projection plans qualify on independent "
                     "physical activations and wide synthetic BF16 input. A serial plan needs >=5% over native and "
                     ">=3% over an already eligible parallel plan. A unique length with no registry keeps the native "
                     "projection. Every timed request uses actual first ID publication and all fixed suffix delivery."}
    args.output.mkdir(parents=True, exist_ok=False)
    save(receipt_path, plan)
    return plan


def qualify(args, plan, device, rms, exclusive):
    student = transfer.checked_weight(matched.CANDIDATE, plan["models"]["student"], device)
    runtime = Rank8SlotPrefillRotary(student.model, rms)
    weights = registry.projection_weights(runtime)
    lookup = {w.data_ptr(): name for name, w in weights.items()}
    model = SimpleNamespace(prefill=lambda ids, _: student.model(ids, use_cache=True, logits_to_keep=1))
    parallel = BoundedSlotProjectionKernel(args.binary, device, transfer.CAP)
    serial = SlotSerialProjectionKernel(args.serial_binary, device, max(plan["registered_lengths"]))
    seeded = torch.Generator(device=device).manual_seed(registry.SEED)
    out = {}
    with olmo_layer_rope(student.model):
        for tag, doc in plan["calibration"].items():
            exclusive()
            n = int(tag)
            sampled = torch.randn((1, n, 4096), dtype=torch.bfloat16, device=device, generator=seeded)
            sampled *= torch.exp2(torch.randint(-6, 7, (1, n, 1), device=device, generator=seeded).float())
            ids = torch.tensor([doc["prompt"]], device=device)
            frames, launch = registry.collect(model, runtime, ids, lookup, profile=True)
            eligible, selected, entries = {}, {}, {}
            for key, (hidden, reference) in frames.items():
                w = weights[key]
                native = partial(torch.nn.functional.linear, hidden, w)
                result, candidates = registry.choose(parallel, hidden, reference, sampled, w, launch[key])
                if result is not None:
                    eligible[key] = asdict(result)
                    selected[key] = {"kind": "parallel", "plan": asdict(result)}
                serial_trials = []
                choices = []
                exact_seed = None
                for shape in registry.designs(launch[key]):
                    if shape.order != "serial_bf16":
                        continue
                    serial_project = partial(serial.project, hidden, w, shape)
                    bad = registry.check(serial_project(), reference)
                    item = {"plan": asdict(shape), "different_actual": bad}
                    serial_trials.append(item)
                    if bad:
                        continue
                    if exact_seed is None:
                        exact_seed = torch.nn.functional.linear(sampled, w)
                    bad = registry.check(serial.project(sampled, w, shape), exact_seed)
                    item["different_seeded"] = bad
                    if bad:
                        continue
                    times = registry.local_times(native, serial_project)
                    item["native_pair"] = times
                    if times["relative_pct"] > -5:
                        continue
                    if result is not None:
                        comparison = registry.local_times(partial(parallel.project, hidden, w, result), serial_project)
                        item["parallel_pair"] = comparison
                        if comparison["relative_pct"] > -3:
                            continue
                    choices.append((times["candidate_us"], shape))
                if choices:
                    best = min(choices, key=lambda opt: opt[0])[1]
                    selected[key] = {"kind": "serial", "plan": asdict(best)}
                entries[key] = {"native": launch[key], "parallel_trials": candidates, "serial_trials": serial_trials}
            if serial.workspace.count_nonzero().item() != 0:
                raise ValueError("A successful serial projection failed to clear its shared semaphore")
            exclusive()
            out[tag] = {"parallel": eligible, "adaptive": selected, "trials": entries}
            save(args.output / "qualification.json", {"protocol_sha256": sha256(args.output / "protocol.json"),
                                                     "lengths": out})
            print(args.domain, n, len(eligible), len(selected),
                  sum(x["kind"] == "serial" for x in selected.values()), flush=True)


class Dispatch:
    def __init__(self, runtime, choices, backends):
        self.weights = registry.projection_weights(runtime)
        self.choices = {(self.weights[name].data_ptr(), int(n)): (item["kind"], ProjectionPlan(**item["plan"]))
                        for n, rows in choices.items() for name, item in rows.items()}
        self.backends = backends
        self.calls = {"parallel": 0, "serial": 0}

    def linear(self, hidden, weight):
        found = self.choices.get((weight.data_ptr(), hidden.shape[1]))
        if found is None:
            return torch.nn.functional.linear(hidden, weight)
        kind, plan = found
        self.calls[kind] += 1
        return self.backends[kind].project(hidden, weight, plan)


def result_table(rows):
    pairs = [(a, b) for a in ARMS[1:] for b in ARMS if a != b]
    rng = np.random.default_rng(serving.SEED)
    out = {}
    for metric in KEYS:
        values = {a: [r["arms"][a][metric] for r in rows] for a in ARMS}
        out[metric] = {"median": {a: median(v) for a, v in values.items()},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                           for a, b in pairs}}
    return out


def serve(args, plan, device, rms, exclusive):
    qualification = original.read(args.output / "qualification.json")
    if (qualification["protocol_sha256"] != sha256(args.output / "protocol.json")
            or set(qualification["lengths"]) != {str(n) for n in plan["registered_lengths"]}):
        raise ValueError("Projection plans do not cover the frozen qualified length range")
    choices = qualification["lengths"]
    roles = {"teacher": "teacher", "student": matched.CANDIDATE}
    weights = {r: transfer.checked_weight(label, plan["models"][r], device) for r, label in roles.items()}
    docs = [(torch.tensor([r["prompt"]], dtype=torch.long, pin_memory=True),
             torch.tensor(r["continuation"], device=device).reshape(original.STEPS - 1, 1, 1)) for r in plan["queue"]]
    lengths = sorted({cpu.shape[1] for cpu, _ in docs})
    parallel = BoundedSlotProjectionKernel(args.binary, device, transfer.CAP)
    serial = SlotSerialProjectionKernel(args.serial_binary, device, max(lengths))
    backends = {"parallel": parallel, "serial": serial}
    with ExitStack() as live:
        for weight in weights.values():
            live.enter_context(olmo_layer_rope(weight.model))
        dense = SharedSlotPrefillRotary(weights["teacher"].model, rms, dense=True)
        compact = Rank8SlotPrefillRotary(weights["student"].model, rms)
        maps = {
            "student_parallel": {n: {name: {"kind": "parallel", "plan": p} for name, p in v["parallel"].items()}
                                 for n, v in choices.items()},
            "student_adaptive": {n: v["adaptive"] for n, v in choices.items()},
        }
        dispatchers = {name: Dispatch(compact, entries, backends) for name, entries in maps.items()}
        reservations = [parallel.workspace_elements(int(n), dispatch.weights[key].shape[0], ProjectionPlan(**p["plan"]))
                        for name, dispatch in dispatchers.items() for n, choices_n in maps[name].items()
                        for key, p in choices_n.items() if p["kind"] == "parallel"]
        if reservations:
            parallel.reserve(max(reservations))
        setup = {}
        cases, proofs = {}, {}
        for n in lengths:
            exclusive()
            seed_cpu = torch.ones((1, n), dtype=torch.long, pin_memory=True)
            seed = matched.prior.common.upload(seed_cpu, device)
            base = {role: matched.Graph(w, seed_cpu, seed_cpu) for role, w in weights.items()}
            cases[n] = {"teacher_cta": original.Variant(base["teacher"], seed, dense.active),
                        "student_native": original.Variant(base["student"], seed, compact.active)}
            setup[n] = {}
            for name, dispatch in dispatchers.items():
                previous = dispatch.calls.copy()
                entries = maps[name].get(str(n), {})
                cases[n][name] = original.Variant(base["student"], seed, partial(transfer.active, compact, dispatch))
                recorded = {k: v - previous[k] for k, v in dispatch.calls.items()}
                if any(count != 3 * sum(p["kind"] == k for p in entries.values()) for k, count in recorded.items()):
                    raise ValueError("Captured route changed from the registered length or native fallback")
                setup[n][name] = recorded
        save(args.output / "setup.json", {"captured_calls": setup,
                                           "parallel_workspace_bytes": parallel.workspace.nbytes if reservations else 0,
                                           "serial_semaphore_bytes": serial.workspace.nbytes})
        for i, (cpu, suffix) in enumerate(docs):
            exclusive()
            ids = matched.prior.common.upload(cpu, device)
            n = cpu.shape[1]
            proofs[i] = {}
            for role, weight in weights.items():
                for mode, continuation in (("fixed", suffix), ("free", None)):
                    weight.install(False)
                    native = matched.prior.native_trace(weight.model, ids, continuation)
                    weight.install(True)
                    for name in (a for a in ARMS if a.startswith(role + "_")):
                        variant = cases[n][name]
                        result = trace(weight.model, variant.prefill, variant.decode, cpu, continuation)
                        check = parity_trace(native, result)
                        proofs[i].setdefault(name, {})[mode] = check
                        if not matched.proof_ok(check, 1, n):
                            save(args.output / "failed_parity.json", proofs)
                            raise ValueError(f"Held native output or valid cache changed at request {i}/{name}/{mode}")
                save(args.output / "parity.json", proofs)
            print(args.domain, i, n, "native fixed and free exact", flush=True)
        rounds_path = args.output / "rounds.json"
        rows = original.read(rounds_path) if rounds_path.exists() else []
        if any(r["order"] != plan["timing_orders"][i] or set(r["arms"]) != set(ARMS) for i, r in enumerate(rows)):
            raise ValueError("Existing measurements changed the complete paired order")

        def queue(name):
            requests = []
            exclusive()
            start = perf_counter()
            for i, (cpu, suffix) in enumerate(docs):
                n = cpu.shape[1]
                r = cases[n][name].measure(cpu, suffix)
                if r["ids"] != proofs[i][name]["fixed"]["old_ids"]:
                    raise ValueError("The timed arm changed actual held delivery")
                requests.append(r)
            wall = 1e3 * (perf_counter() - start)
            exclusive()
            if serial.workspace.count_nonzero().item() != 0:
                raise ValueError("Serial replay released a nonzero phase semaphore")
            return {"requests": requests, "queue_wall_ms": wall,
                    "ttft_sum_ms": sum(r["ttft_ms"] for r in requests),
                    "ttft_median_ms": median(r["ttft_ms"] for r in requests),
                    "last_request_ttft_ms": requests[-1]["ttft_ms"],
                    "service_sum_ms": sum(r["wall_ms"] for r in requests)}

        if len(rows) < len(plan["timing_orders"]):
            for arm in ARMS:
                queue(arm)
        for order in plan["timing_orders"][len(rows):]:
            values = {arm: queue(arm) for arm in order}
            rows.append({"order": order, "arms": values})
            save(rounds_path, rows)
            print(args.domain, len(rows), {a: [round(v["ttft_sum_ms"], 2), round(v["queue_wall_ms"], 2)]
                                          for a, v in values.items()}, flush=True)
        save(args.output / "result.json", result_table(rows))
        names = ("protocol.json", "qualification.json", "setup.json", "parity.json", "rounds.json", "result.json")
        save(args.output / "outcome.json", {"exact": True, "pins": {f: sha256(args.output / f) for f in names}})


@torch.inference_mode()
def run(args):
    plan = freeze(args)
    if args.plan_only:
        return
    if (args.output / "outcome.json").exists() and not args.qualify:
        outcome = original.read(args.output / "outcome.json")
        if not outcome["exact"] or any(sha256(args.output / p) != h for p, h in outcome["pins"].items()):
            raise ValueError("The existing measured output changed")
        return
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.empty(1, device=device)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    owner = [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]

    def exclusive():
        if len(owner) != 1 or [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)] != owner:
            raise RuntimeError("The selected GPU must have exactly the original benchmark compute context")

    try:
        exclusive()
        rms = SharedRMSRoPE(args.rms_binary, device, cooperative=True)
        (qualify if args.qualify else serve)(args, plan, device, rms, exclusive)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(LENGTHS), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    for name in ("output", "binary", "serial-binary", "rms-binary"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    run(parser.parse_args())
