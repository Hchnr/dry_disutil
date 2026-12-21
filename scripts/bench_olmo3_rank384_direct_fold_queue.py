"""Measure direct split-K fold on a new mixed queue with the same native checked weights."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_rank384_projection_transfer as transfer
import bench_olmo3_rank384_short_projection_queue as earlier
import bench_olmo3_rank384_unique_prefill as original
import bench_olmo_paired_parent_real_attention as matched
import numpy as np
import pynvml
import torch
import triton
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, trace
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_direct_slot_fold import DirectRank8SlotPrefillRotary, DirectSlotFold, FoldInput
from drydistill.olmo3_direct_slot_fold import PartialSlotProjectionKernel as Partial
from drydistill.olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary
from drydistill.olmo3_slot_serial_projection import SlotSerialProjectionKernel
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope

PREVIOUS = Path("reports/query_compact/olmo3_rank384_short_projection_queue")
LONG = Path("reports/query_compact/olmo3_rank384_unique_prefill")
ARMS = ("teacher_cta", "student_registered", "student_direct", "student_direct_parallel")
NEW_LENGTHS = {"pg19": (257, 897), "c4": (271, 853)}


def admitted(path):
    final = original.read(path / "outcome.json")
    if not final["exact"] or any(sha256(path / f) != h for f, h in final["pins"].items()):
        raise ValueError("The locked serving or projection source no longer matches its exact proof")


def freeze(args):
    pin = args.output / "protocol.json"
    binary = (args.parallel, args.serial, args.rms, args.fold)
    if pin.is_file():
        p = original.read(pin)
        if (p["domain"] != args.domain or p["gpu"] != args.gpu or len(p["orders"]) != args.rounds
                or any(str(f) not in p["pins"] for f in binary)
                or any(sha256(Path(f)) != h for f, h in p["pins"].items())):
            raise ValueError("Resume requires the same documents, original code and tested geometry")
        return p
    short = PREVIOUS / args.domain
    long = LONG / f"{args.domain}_projection"
    admitted(short)
    admitted(long)
    short_plan, long_plan = (original.read(p / "protocol.json") for p in (short, long))
    if short_plan["models"] != long_plan["models"] or short_plan["quality"]["qualification"] != "pass":
        raise ValueError("Both locked registries must cover the same quality-qualified physical checkpoint")
    tokenizer_path = Path(short_plan["models"]["teacher"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    previous = list(short_plan["queue"]) + list(short_plan["calibration"].values()) + [long_plan["held"]]
    screened, prefixes, sources = matched.known_runtime_inputs()
    screened.update(r["id"] for r in previous)
    screened.add(long_plan["qualification"]["id"])
    windows = set().union(*(bounded.windows(r["prompt"] + r["continuation"]) for r in previous))
    provenance = original.cold.earlier.C4_PROVENANCE if args.domain == "c4" else ()
    hosts = {r["id"]: r["canonical_hostname"] for f in provenance for r in original.read(f)}
    seen_hosts = {hosts[key] for key in screened if key in hosts}
    checked_ids, checked_hosts = sorted(screened), sorted(seen_hosts)
    tail_path = original.ROOT.parent / "plan.json"
    tail = set(original.read(tail_path)["selected_ids"])
    data_file = original.cold.earlier.DATA[args.domain]
    candidates = [json.loads(line) for line in data_file.read_text().splitlines() if line]
    candidates.sort(key=lambda r: hashlib.sha256(f"rank384-direct-fold-v1/{args.domain}/{r['id']}".encode()).digest())
    short_lengths = short_plan["registered_lengths"]
    fresh_a, fresh_b = NEW_LENGTHS[args.domain]
    long_n = long_plan["rows"]
    orders = (short_lengths[0], long_n, short_lengths[1], fresh_a, short_lengths[2],
              short_lengths[1], long_n, short_lengths[0], fresh_b, short_lengths[2])
    queue = []
    for n in orders:
        for row in candidates:
            key = row["id"]
            host = hosts.get(key)
            if key in screened or (host is not None and host in seen_hosts):
                continue
            ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:n + original.STEPS - 1]
            if len(ids) != n + original.STEPS - 1 or tuple(ids[:64]) in prefixes:
                continue
            if not any(t in tail for t in ids[:n]) or not any(t in tail for t in ids[n:]):
                continue
            own = set(bounded.windows(ids))
            if windows.isdisjoint(own):
                screened.add(key)
                if host is not None:
                    seen_hosts.add(host)
                windows.update(own)
                queue.append({"id": key, "host": host, "prompt": ids[:n], "continuation": ids[n:],
                              "prefill_tail_ids": sum(t in tail for t in ids[:n])})
                break
        else:
            raise ValueError(f"Expected another authentic independent {n}-token prompt")
    short_q = original.read(short / "qualification.json")["lengths"]
    long_q = original.read(long / "qualification.json")["plans"]
    all_parallel = {n: {k: {"kind": "parallel", "plan": v} for k, v in x["parallel"].items()}
                    for n, x in short_q.items()}
    all_parallel[str(long_n)] = {k: {"kind": "parallel", "plan": v} for k, v in long_q.items()}
    registered = {n: x["adaptive"] for n, x in short_q.items()} | {str(long_n): all_parallel[str(long_n)]}
    files = [Path(__file__), Path(earlier.__file__), Path(original.__file__), Path(transfer.__file__),
             Path("scripts/olmo3_slot_direct_fold.cu"), Path("scripts/olmo3_slot_shared_rms_rope.cu"),
             Path("src/drydistill/olmo3_direct_slot_fold.py"), tokenizer_path, tail_path, data_file, *provenance, *binary]
    files.extend(p / f for f in ("protocol.json", "qualification.json", "outcome.json") for p in (short, long))
    plan = {"domain": args.domain, "gpu": args.gpu, "models": short_plan["models"], "quality": short_plan["quality"],
            "queue": queue, "qualified": registered, "all_parallel": all_parallel,
            "excluded_ids": checked_ids, "excluded_hosts": checked_hosts, "unregistered_lengths": [fresh_a, fresh_b],
            "orders": [list(ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]) for i in range(args.rounds)],
            "cap_bytes": transfer.CAP, "pins": sources | {str(f): sha256(f) for f in files},
            "scope": "New independent B1 inputs, no weight copy. Directly restore from the exact already registered "
                     "raw split-K partials only where the paired intermediate states fit a shared 64 MiB slab. "
                     "Use the same FP32 fold order, BF16 casts, eight-term sum and CTA native-order RMS/RoPE. "
                     "Where direct restore is not applicable, replay the existing native or registered path. "
                     "Whole CUDA graph comparisons use equal CTA teacher, intact decode and true output delivery."}
    args.output.mkdir(parents=True, exist_ok=False)
    save(pin, plan)
    return plan


class Dispatch(earlier.Dispatch):
    def layout(self, n, weights):
        active = []
        for weight in weights:
            route = self.choices.get((weight.data_ptr(), n))
            if route is None or route[0] != "parallel":
                active.append((None, 0))
                continue
            _, plan = route
            size = n * triton.cdiv(weight.shape[0], 8) * 8 * plan.parts
            active.append((plan, size) if 4 * size <= transfer.CAP else (None, 0))
        if 4 * sum(size for _, size in active) > transfer.CAP:
            smaller = min(range(2), key=lambda i: active[i][1])
            active[smaller] = (None, 0)
        return active

    def staged(self, hidden, weights):
        layout = self.layout(hidden.shape[1], weights)
        if not any(plan is not None for plan, _ in layout):
            return None
        outputs = [None, None]
        # The materialized counterpart may use the same slab. Finish it before staging either side.
        for i, (plan, _) in enumerate(layout):
            if plan is None:
                thin = self.linear(hidden, weights[i])
                outputs[i] = FoldInput(thin, thin.shape[-1])
        offset = 0
        for i, (plan, size) in enumerate(layout):
            if plan is not None:
                outputs[i] = self.backends["parallel"].stage(hidden, weights[i], plan, offset)
                offset += size
        return outputs


def reservations(dispatch, runtime, lengths):
    kernel = dispatch.backends["parallel"]
    normal = [kernel.workspace_elements(n, w.shape[0], plan)
              for n in lengths for w in dispatch.weights.values()
              for mode, plan in (dispatch.choices.get((w.data_ptr(), n), (None, None)),) if mode == "parallel"]
    together = [sum(size for _, size in dispatch.layout(n, pair.weights))
                for n in lengths for pair in runtime.pairs]
    return max([0, *normal, *together])


def result_table(rows, queue):
    rng = np.random.default_rng(serving.SEED)
    pairs = [(a, b) for a in ARMS[1:] for b in ARMS if a != b]

    def summary(values):
        return {"median": {arm: median(v) for arm, v in values.items()},
                "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                    [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                    for a, b in pairs}}

    metrics = ("queue_wall_ms", "ttft_sum_ms", "ttft_median_ms")
    overall = {k: summary({a: [r["arms"][a][k] for r in rows] for a in ARMS}) for k in metrics}
    sizes = [len(q["prompt"]) for q in queue]
    per_shape = {}
    for n in sorted(set(sizes)):
        indexes = [i for i, size in enumerate(sizes) if size == n]
        per_shape[n] = summary({a: [median(r["arms"][a]["requests"][i]["ttft_ms"] for i in indexes) for r in rows]
                                for a in ARMS})
    return {"overall": overall, "per_shape": per_shape}


@torch.inference_mode()
def run(args):
    plan = freeze(args)
    if args.plan_only:
        return
    done = args.output / "outcome.json"
    if done.is_file():
        finish = original.read(done)
        if not finish["exact"] or any(sha256(args.output / f) != h for f, h in finish["pins"].items()):
            raise ValueError("A completed result changed")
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
            raise RuntimeError("This timed candidate must own the GPU compute context")

    exclusive()
    with ExitStack() as live:
        live.callback(pynvml.nvmlShutdown)
        weights = {r: transfer.checked_weight(label, plan["models"][r], device)
                   for r, label in (("teacher", "teacher"), ("student", matched.CANDIDATE))}
        for w in weights.values():
            live.enter_context(olmo_layer_rope(w.model))
        rms = SharedRMSRoPE(args.rms, device, cooperative=True)
        folded = DirectSlotFold(args.fold, rms)
        dense = SharedSlotPrefillRotary(weights["teacher"].model, rms, dense=True)
        compact = Rank8SlotPrefillRotary(weights["student"].model, rms)
        docs = [(torch.tensor([q["prompt"]], dtype=torch.long, pin_memory=True),
                 torch.tensor(q["continuation"], device=device).reshape(original.STEPS - 1, 1, 1)) for q in plan["queue"]]
        lengths = sorted({cpu.shape[1] for cpu, _ in docs})
        parallel = Partial(args.parallel, device, transfer.CAP)
        serial = SlotSerialProjectionKernel(args.serial, device, max(lengths))
        backends = {"parallel": parallel, "serial": serial}
        mixed = Dispatch(compact, plan["qualified"], backends)
        plain = Dispatch(compact, plan["all_parallel"], backends)
        parallel.reserve(max(reservations(mixed, compact, lengths), reservations(plain, compact, lengths)))
        folded_mixed = DirectRank8SlotPrefillRotary(weights["student"].model, rms, folded, mixed)
        folded_plain = DirectRank8SlotPrefillRotary(weights["student"].model, rms, folded, plain)
        scopes = {"teacher_cta": dense.active, "student_registered": partial(transfer.active, compact, mixed),
                  "student_direct": partial(transfer.active, folded_mixed, mixed),
                  "student_direct_parallel": partial(transfer.active, folded_plain, plain)}
        cases, captures = {}, {}
        for n in lengths:
            exclusive()
            seed_cpu = torch.ones((1, n), dtype=torch.long, pin_memory=True)
            seed = matched.prior.common.upload(seed_cpu, device)
            baseline = {r: matched.Graph(w, seed_cpu, seed_cpu) for r, w in weights.items()}
            cases[n] = {}
            captures[n] = {}
            for arm, scope in scopes.items():
                current = {"student_direct": folded_mixed, "student_direct_parallel": folded_plain}.get(arm)
                before = current.direct_counts if current is not None else (0, 0)
                cases[n][arm] = original.Variant(baseline[arm.split("_")[0]], seed, scope)
                after = current.direct_counts if current is not None else (0, 0)
                delta = [x - y for x, y in zip(after, before, strict=True)]
                if n in plan["unregistered_lengths"] and any(delta):
                    raise ValueError("An unregistered prompt length did not use native fallback")
                captures[n][arm] = {"folded_pairs_three_calls": delta[0], "folded_sides_three_calls": delta[1]}
        save(args.output / "setup.json", {"captured": captures, "combined_workspace_bytes": parallel.workspace.nbytes,
                                           "serial_semaphore_bytes": serial.workspace.nbytes,
                                           "exclusive_pid": owner[0]})
        proof_path = args.output / "parity.json"
        proofs = original.read(proof_path) if proof_path.exists() else {}
        for i, (cpu, suffix) in enumerate(docs):
            key = str(i)
            saved = proofs.get(key)
            if saved and all(arm in saved and set(saved[arm]) == {"forced", "free"} for arm in ARMS):
                continue
            exclusive()
            n = cpu.shape[1]
            ids = matched.prior.common.upload(cpu, device)
            proofs[key] = {}
            for role, weight in weights.items():
                for name, fixed in (("forced", suffix), ("free", None)):
                    weight.install(False)
                    native = matched.prior.native_trace(weight.model, ids, fixed)
                    weight.install(True)
                    for arm in (a for a in ARMS if a.startswith(role + "_")):
                        variant = cases[n][arm]
                        got = trace(weight.model, variant.prefill, variant.decode, cpu, fixed)
                        proof = parity_trace(native, got)
                        proofs[key].setdefault(arm, {})[name] = proof
                        if not matched.proof_ok(proof, 1, n):
                            save(args.output / "failed_parity.json", proofs)
                            raise ValueError(f"Native BF16 logits, outputs or cache changed at {i}/{arm}/{name}")
            save(proof_path, proofs)
            print(args.domain, i, n, "original exact", flush=True)

        def queue(arm):
            exclusive()
            start = perf_counter()
            requests = []
            for i, (cpu, suffix) in enumerate(docs):
                result = cases[cpu.shape[1]][arm].measure(cpu, suffix)
                if result["ids"] != proofs[str(i)][arm]["forced"]["old_ids"]:
                    raise ValueError("A timed request changed physical rolling output")
                requests.append(result)
            wall = (perf_counter() - start) * 1e3
            exclusive()
            if serial.workspace.count_nonzero().item():
                raise ValueError("The registered serial semaphores did not reset")
            return {"requests": requests, "queue_wall_ms": wall,
                    "ttft_sum_ms": sum(row["ttft_ms"] for row in requests),
                    "ttft_median_ms": median(row["ttft_ms"] for row in requests)}

        times = args.output / "rounds.json"
        rows = original.read(times) if times.exists() else []
        if any(row["order"] != plan["orders"][i] or set(row["arms"]) != set(ARMS) for i, row in enumerate(rows)):
            raise ValueError("Existing rounds are not a frozen complete prefix")
        if len(rows) < len(plan["orders"]):
            for arm in ARMS:
                queue(arm)
        for order in plan["orders"][len(rows):]:
            result = {arm: queue(arm) for arm in order}
            rows.append({"order": order, "arms": result, "owner": owner[0]})
            save(times, rows)
            print(args.domain, len(rows), {arm: [round(v["ttft_sum_ms"], 2), round(v["queue_wall_ms"], 2)]
                                          for arm, v in result.items()}, flush=True)
    save(args.output / "result.json", result_table(rows, plan["queue"]))
    names = ("protocol.json", "setup.json", "parity.json", "rounds.json", "result.json")
    save(done, {"exact": True, "pins": {f: sha256(args.output / f) for f in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(NEW_LENGTHS), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    for key in ("output", "parallel", "serial", "rms", "fold"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    run(parser.parse_args())
