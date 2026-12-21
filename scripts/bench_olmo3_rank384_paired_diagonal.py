"""Qualify paired native-order FP32 repair and measure independent B1 first tokens."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_rank384_direct_fold_queue as prev
import bench_olmo3_rank384_projection_transfer as transfer
import bench_olmo3_rank384_rolling_b2 as rolling
import bench_olmo3_rank384_short_projection_queue as earlier
import bench_olmo3_rank384_unique_prefill as original
import bench_olmo_paired_parent_real_attention as matched
import numpy as np
import pynvml
import torch
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, timing, trace
from tokenizers import Tokenizer

from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode
from drydistill.olmo3_embedded_prefill_graph import CapturedOlmo3EmbeddedPrefill
from drydistill.olmo3_fused_dynamic_rollout import CapturedOlmo3FusedDynamicDecode
from drydistill.olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary, _square_rank8
from drydistill.olmo3_slot_paired_diagonal import PairedDiagonalKernel, PairedDiagonalPrefill
from drydistill.olmo3_slot_serial_projection import SlotSerialProjectionKernel
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope


LENGTHS = {"pg19": (191, 611, 1217), "c4": (173, 659, 1183)}
ARMS = ("teacher_cta", "student_registered", "student_paired")
STEPS = 12
ROLLING = rolling.SOURCE.with_name("olmo3_rank384_rolling_b2")


def freeze(args):
    protocol = args.output / "protocol.json"
    if protocol.exists():
        plan = original.read(protocol)
        if ((plan["domain"], plan["gpu"], len(plan["orders"])) != (args.domain, args.gpu, args.rounds)
                or any(sha256(Path(p)) != h for p, h in plan["pins"].items())):
            raise ValueError("The frozen experiment must keep its sources, scope and receipt order")
        return plan
    source = rolling.SOURCE / args.domain
    last = ROLLING / args.domain
    prev.admitted(source)
    prev.admitted(last)
    parent = original.read(source / "protocol.json")
    recent = original.read(last / "protocol.json")
    if parent["models"] != recent["models"] or parent["quality"]["qualification"] != "pass":
        raise ValueError("Expected the unchanged quality-qualified rank-384 and intact weights")
    seen, prefixes, history = matched.known_runtime_inputs()
    screened = list(parent["queue"]) + list(recent["queue"])
    seen.update(r["id"] for r in screened)
    seen.update(recent["excluded_ids"])
    windows = {win for r in screened for win in bounded.windows(r["prompt"] + r.get("continuation", []))}
    provenance = original.cold.earlier.C4_PROVENANCE if args.domain == "c4" else ()
    hosts = {r["id"]: r["canonical_hostname"] for f in provenance for r in original.read(f)}
    used_hosts = {hosts[k] for k in seen if k in hosts}
    tail_path = original.ROOT.parent / "plan.json"
    tail = set(original.read(tail_path)["selected_ids"])
    data = original.cold.earlier.DATA[args.domain]
    candidates = [json.loads(line) for line in data.read_text().splitlines() if line]
    candidates.sort(key=lambda r: hashlib.sha256(f"rank384-paired-diagonal-v1/{args.domain}/{r['id']}".encode()).digest())
    tokenizer_path = Path(parent["models"]["teacher"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def document(n):
        for row in candidates:
            key = row["id"]
            host = hosts.get(key)
            if key in seen or host in used_hosts:
                continue
            raw = tokenizer.encode(row["text"], add_special_tokens=False).ids
            for offset in (0, 64, 128, 192):
                ids = raw[offset:offset + n + STEPS - 1]
                if (len(ids) != n + STEPS - 1 or tuple(ids[:64]) in prefixes
                        or not any(t in tail for t in ids[:n])):
                    continue
                new = set(bounded.windows(ids))
                if windows.isdisjoint(new):
                    seen.add(key)
                    if host is not None:
                        used_hosts.add(host)
                    windows.update(new)
                    return {"id": key, "host": host, "offset": offset, "prompt": ids[:n], "continuation": ids[n:]}
        raise ValueError(f"No independent document available at {n} tokens")

    # Draw the longer fixture first so short prompts cannot consume the eligible long documents.
    shapes = {str(n): {"qualification": document(n), "held": [document(n), document(n)]}
              for n in sorted(LENGTHS[args.domain], reverse=True)}
    locked = [Path(__file__), Path(rolling.__file__), Path(earlier.__file__), Path(transfer.__file__),
              Path("src/drydistill/olmo3_slot_paired_diagonal.py"), Path("scripts/olmo3_slot_paired_diagonal.cu"),
              args.binary, args.rms, args.parallel, args.serial, tail_path, tokenizer_path, data, *provenance,
              *(x / f for x in (source, last) for f in ("protocol.json", "outcome.json"))]
    rotations = [ARMS[i:] + ARMS[:i] for i in range(len(ARMS))]
    orders = [list(rotations[i % 3] if (i // 3) % 2 == 0 else rotations[i % 3][::-1]) for i in range(args.rounds)]
    plan = {"domain": args.domain, "gpu": args.gpu, "models": parent["models"], "quality": parent["quality"],
            "shapes": shapes, "qualified_projection": parent["qualified"], "orders": orders,
            "raw_diagonal_equality_required": True, "enable_even_if_no_local_speedup": True,
            "pins": history | {str(f): sha256(f) for f in locked},
            "scope": "Independent calibration on true activations and seeded wide BF16, then two held docs per "
                     "shape. Same CTA RMS/RoPE, original projection dispatch and decode graph per role. Serial "
                     "B1 no-load arrival, read first ID before continuation, no prompt cache. Current exact "
                     "graph compared to each same-weight native BF16 before timing."}
    args.output.mkdir(parents=True, exist_ok=False)
    save(protocol, plan)
    return plan


class Prefill:
    def __init__(self, weight, example, seed, scope):
        self.weight = weight
        self.model = weight.model
        self.scope = scope
        self.graph = CapturedOlmo3EmbeddedPrefill(self.model, seed, scope)
        self.sparse = None if weight.fast is None else matched.prior.PairedParentSparsePrefill(weight.embedding,
                                                                                           example.shape)

    def __call__(self, cpu):
        if self.sparse is None:
            return self.graph(matched.prior.common.upload(cpu, self.model.device))
        self.graph.hidden.copy_(self.sparse(cpu))
        self.graph.graph.replay()
        return self.graph.output


def timed_kernels(functions, device):
    captures = {}
    for name, func in functions.items():
        func()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = func()
        captures[name] = graph, output
    rows = []
    order = list(functions)
    for i in range(6):
        row = {}
        for name in (order if i % 2 == 0 else order[::-1]):
            graph, _ = captures[name]
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(24):
                graph.replay()
            stop.record()
            stop.synchronize()
            row[name] = start.elapsed_time(stop) * 1000 / 24
        rows.append(row)
    return rows


@torch.inference_mode()
def qualify(weight, runtime, kernel, sample, n):
    device = weight.model.device
    generator = torch.Generator(device=device).manual_seed(0x172013)
    random = torch.randn((1, n, 4096), device=device, dtype=torch.bfloat16, generator=generator)
    random *= torch.exp2(torch.randint(-7, 7, random.shape, device=device, generator=generator))
    refs = []
    local = []

    def observe(pair, index):
        def hook(_module, args, kwargs):
            real = args[0] if args else kwargs["hidden_states"]
            result = {}
            for label, hidden in (("natural", real), ("wide_bf16", random)):
                diag = pair.diagonal
                native = tuple(hidden.float().square() @ d for d in diag)
                candidate, _ = kernel(hidden, diag)
                result[label] = [int((a.view(torch.int32) == b.view(torch.int32)).sum())
                                 for a, b in zip(native, candidate, strict=True)]
            refs.append(result)
            if index in (0, 15, 31):
                thin = tuple(torch.nn.functional.linear(real, w) for w in pair.weights)
                sq = torch.empty_like(real, dtype=torch.float32)
                rank = tuple(real.new_empty((1, n), dtype=torch.float32) for _ in thin)
                diag = pair.diagonal

                def old():
                    _square_rank8[(n, 8)](real, *thin, *(t.shape[-1] for t in thin), *pair.active,
                                          sq, *rank, 4096, 512, enable_fp_fusion=False)
                    return tuple(sq @ d for d in diag), rank

                def new():
                    return kernel(real, diag, thin, pair.active)

                # Check the stored rank sums alongside the independently checked diagonals.
                before, after = old(), new()
                rank_exact = all(a.view(torch.int32).equal(b.view(torch.int32))
                                 for a, b in zip(before[1], after[1], strict=True))
                if not rank_exact:
                    raise ValueError("The fused carrier sum changed original FP32 bits")
                local.append((index, old, new))
        return hook

    with ExitStack() as hooks:
        for i, (attention, pair) in enumerate(zip(runtime.attentions, runtime.pairs, strict=True)):
            hooks.callback(attention.register_forward_pre_hook(observe(pair, i), with_kwargs=True).remove)
        weight.model(input_ids=sample, use_cache=True, logits_to_keep=1)
    if len(refs) != 32:
        raise ValueError("The real qualification did not observe every attention layer")
    exact = all(n == a == b for r in refs for a, b in r.values())
    performance = {layer: timed_kernels({"native": old, "paired": new}, device)
                   for layer, old, new in local} if exact else {}
    return {"fp32_exact": exact, "shape": n, "exact_by_layer": refs, "local_kernel_us": performance}


def summarize(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = (("student_paired", "student_registered"), ("student_paired", "teacher_cta"))
    out = {}
    for key in ("ttft_ms", "ttft_cuda_ms", "wall_ms"):
        values = {a: [median(req[key] for req in r["arms"][a]) for r in rows] for a in ARMS}
        out[key] = {"median": {a: median(v) for a, v in values.items()},
                    "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                        [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                        for a, b in pairs}}
    return out


@torch.inference_mode()
def run(args):
    plan = freeze(args)
    if args.plan_only:
        return
    done = args.output / "outcome.json"
    if done.exists():
        prev.admitted(args.output)
        return
    device = torch.device(f"cuda:{args.gpu}")
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    pids = partial(pynvml.nvmlDeviceGetComputeRunningProcesses, handle)
    if pids():
        raise RuntimeError("Expected an empty H100 before creating a context")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.empty(1, device=device)
    owner = tuple(p.pid for p in pids())

    def exclusive():
        if len(owner) != 1 or tuple(p.pid for p in pids()) != owner:
            raise RuntimeError("The H100 lost its exclusive timing lease")

    exclusive()
    weights = {role: transfer.checked_weight(label, plan["models"][role], device)
               for role, label in (("teacher", "teacher"), ("student", matched.CANDIDATE))}
    print(args.domain, "two physical checkpoints verified", flush=True)
    rms = SharedRMSRoPE(args.rms, device, cooperative=True)
    fused = PairedDiagonalKernel(args.binary, device)
    with ExitStack() as live:
        live.callback(pynvml.nvmlShutdown)
        for weight in weights.values():
            live.enter_context(olmo_layer_rope(weight.model))
        dense = SharedSlotPrefillRotary(weights["teacher"].model, rms, dense=True)
        compact = Rank8SlotPrefillRotary(weights["student"].model, rms)
        parallel = BoundedSlotProjectionKernel(args.parallel, device, transfer.CAP)
        serial = SlotSerialProjectionKernel(args.serial, device, max(LENGTHS[args.domain]))
        projections = earlier.Dispatch(compact, plan["qualified_projection"], {"parallel": parallel, "serial": serial})
        parallel.reserve(max([0, *(parallel.workspace_elements(n, w.shape[0], p)
                                  for n in LENGTHS[args.domain] for w in projections.weights.values()
                                  for kind, p in [projections.choices.get((w.data_ptr(), n), (None, None))]
                                  if kind == "parallel")]))
        detection = {a: {} for a in LENGTHS[args.domain]}
        for n in LENGTHS[args.domain]:
            sample = torch.tensor([plan["shapes"][str(n)]["qualification"]["prompt"]], device=device)
            detection[n] = qualify(weights["student"], compact, fused, sample, n)
            print(args.domain, n, "FP32 qualification", detection[n]["fp32_exact"], flush=True)
        save(args.output / "qualification.json", detection)
        admitted = {n for n, state in detection.items() if state["fp32_exact"]}
        candidate = PairedDiagonalPrefill(weights["student"].model, rms, fused, admitted)
        scopes = {"teacher_cta": dense.active, "student_registered": partial(transfer.active, compact, projections),
                  "student_paired": partial(transfer.active, candidate, projections)}
        summary_by_shape = {}
        for n in LENGTHS[args.domain]:
            work = args.output / str(n)
            work.mkdir(exist_ok=True)
            if (work / "outcome.json").exists():
                prev.admitted(work)
                summary_by_shape[str(n)] = original.read(work / "result.json")
                continue
            exclusive()
            before_calls = sum(p.paired_diagonal_calls for p in candidate.pairs)
            seed = torch.ones((1, n), device=device, dtype=torch.long)
            sub = [weights["teacher"], weights["student"]]
            for weight in sub:
                weight.install(True)
            pair = CompactOlmo3ShortRankPairs(sub[1].model)
            decoders = {"teacher": CapturedOlmo3DynamicDecode(sub[0].model, seed, STEPS - 1),
                        "student": CapturedOlmo3FusedDynamicDecode(sub[1].model, seed, STEPS - 1, pair)}
            cases = {arm: Prefill(weights[arm.split("_")[0]], seed, seed, scope) for arm, scope in scopes.items()}
            new_calls = sum(p.paired_diagonal_calls for p in candidate.pairs) - before_calls
            if new_calls != (96 if n in admitted else 0):
                raise ValueError("The captured route missed its declared layer or fallback scope")
            docs = [(torch.tensor([r["prompt"]], dtype=torch.long, pin_memory=True),
                     torch.tensor(r["continuation"], device=device).reshape(STEPS - 1, 1, 1))
                    for r in plan["shapes"][str(n)]["held"]]
            proofs = {}
            for i, (cpu, suffix) in enumerate(docs):
                proofs[i] = {}
                ids = matched.prior.common.upload(cpu, device)
                for role, weight in weights.items():
                    for mode, fixed in (("forced", suffix), ("greedy", None)):
                        weight.install(False)
                        expected = rolling.native(weight.model, ids, STEPS, fixed)
                        weight.install(True)
                        for arm in (a for a in ARMS if a.startswith(role + "_")):
                            got = trace(weight.model, cases[arm], decoders[role], cpu, fixed)
                            proof = parity_trace(expected, got)
                            proofs[i].setdefault(arm, {})[mode] = proof
                            if not proof["exact"]:
                                save(work / "failed_parity.json", proofs)
                                raise ValueError(f"The original BF16 logits, output or effective cache changed in {arm}")
            save(work / "parity.json", proofs)
            rows = []
            for order in plan["orders"]:
                exclusive()
                result = {}
                for arm in order:
                    role = arm.split("_")[0]
                    result[arm] = []
                    for i, (cpu, _) in enumerate(docs):
                        # A non-None placeholder selects the complete timing branch; replay remains greedy.
                        def greedy(out, first, ignored):
                            return decoders[role].replay(out, first, None)
                        adapter = SimpleNamespace(replay=greedy)
                        measured = timing(weights[role].model, cases[arm], adapter, cpu, decoders[role].forced)
                        if measured["ids"] != proofs[i][arm]["greedy"]["old_ids"]:
                            raise ValueError("Actual delivered output changed in an isolated timed request")
                        result[arm].append(measured)
                rows.append({"order": order, "arms": result})
            exclusive()
            if serial.workspace.count_nonzero().item():
                raise ValueError("Original registered split-K did not reset its semaphore")
            save(work / "rounds.json", rows)
            summary_by_shape[str(n)] = summarize(rows)
            save(work / "result.json", summary_by_shape[str(n)])
            names = ("parity.json", "rounds.json", "result.json")
            save(work / "outcome.json", {"exact": True, "certified_diagonal": n in admitted,
                                        "prefill_capture_calls": new_calls,
                                        "pins": {f: sha256(work / f) for f in names}})
            print(args.domain, n, summary_by_shape[str(n)]["ttft_ms"], flush=True)
            del cases, decoders, pair
    save(args.output / "result.json", summary_by_shape)
    names = ["protocol.json", "qualification.json", "result.json",
             *(f"{n}/outcome.json" for n in LENGTHS[args.domain])]
    save(done, {"exact": True, "pins": {f: sha256(args.output / f) for f in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(LENGTHS), required=True)
    parser.add_argument("--gpu", type=int, choices=(6, 7), required=True)
    parser.add_argument("--rounds", type=int, default=6)
    for key in ("output", "binary", "rms", "parallel", "serial"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    run(parser.parse_args())
