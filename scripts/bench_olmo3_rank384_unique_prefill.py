"""Profile and optimize native first-token prefill on the qualified rank-384 OLMo 3 7B."""

import argparse
import gc
import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_lossless_prompt_cache as cold
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo_paired_parent_real_attention as matched
import numpy as np
import pynvml
import torch
from bench_olmo_vocab_tail_embedded_prefill import (
    cache_sha,
    measure_graph_creation,
    parity_trace,
    timing,
    trace,
)
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope

ROOT = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap")
LENGTHS = {"c4": (297, 583, 1183), "pg19": (318, 641, 1217)}
ARMS = ("teacher_original", "student_original", "teacher_cta", "student_cta", "student_rank8")
METRICS = ("ttft_ms", "ttft_cuda_ms", "wall_ms", "decode_ms_per_token", "request_peak_extra_bytes")
STEPS = matched.STEPS


def read(path):
    return json.loads(path.read_text())


def freeze(args):
    if args.resume:
        plan = read(args.output / "protocol.json")
        if (plan["domain"] != args.domain or plan["gpu"] != args.gpu or len(plan["orders"]) != args.rounds
                or str(args.rms_binary) not in plan["sha256"]
                or any(sha256(Path(p)) != h for p, h in plan["sha256"].items())):
            raise ValueError("Resume requires the same checkpoints, executable and exact prompts")
        return plan
    quality_path = ROOT / "original_utility/protocol.json"
    decisions = ROOT / "original_utility/quality_gate_decisions.json"
    score = read(quality_path)
    roles = {"teacher": "teacher", "student": matched.CANDIDATE}
    constructed = read(ROOT / "construction.json")["model"]
    quality = read(decisions)[matched.CANDIDATE]
    if quality["qualification"] != "pass" or quality["parameters"] != 6_849_500_672:
        raise ValueError("Use the original-utility-qualified rank-384 physical checkpoint")
    models = {role: {"path": score["model_paths"][key], "params": count,
                     "sha256": {name: v["sha256"] for name, v in score["frozen_files"][key].items()}}
              for (role, key), count in zip(roles.items(), (7_298_011_136, 6_849_500_672), strict=True)}
    if (models["student"]["sha256"] != constructed["sha256"]
            or models["student"]["sha256"]["tokenizer.json"] != models["teacher"]["sha256"]["tokenizer.json"]):
        raise ValueError("The construction and native tokenizer must match the original qualification")
    tokenizer_path = Path(models["teacher"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    selection_path = ROOT.parent / "plan.json"
    tails = set(read(selection_path)["selected_ids"])
    earlier_path = cold.REFERENCE / args.domain / "protocol.json"
    old_burst_path = Path("reports/query_compact/olmo3_lossless_prompt_cache") / f"{args.domain}_unique/protocol.json"
    burst = read(old_burst_path)
    history = list(burst["documents"].values())
    tested, prefixes, sources = matched.known_runtime_inputs()
    tested.update(row["id"] for row in history)
    seen_windows = set().union(*(bounded.windows(r["prompt"] + r["continuation"]) for r in history))
    hosts = ({r["id"]: r["canonical_hostname"] for p in cold.earlier.C4_PROVENANCE for r in read(p)}
             if args.domain == "c4" else {})
    seen_hosts = {hosts[key] for key in tested if key in hosts} | set(burst["previous_hosts_excluded"])
    source = cold.earlier.DATA[args.domain]
    rows = [json.loads(line) for line in source.read_text().splitlines() if line]
    rows.sort(key=lambda x: hashlib.sha256(f"rank384-cold-prefill-v1/{args.domain}/{x['id']}".encode()).digest())
    cases = {}
    for n in reversed(LENGTHS[args.domain]):
        for row in rows:
            key = row["id"]
            host = hosts.get(key)
            if key in tested or (host is not None and host in seen_hosts):
                continue
            seq = tokenizer.encode(row["text"], add_special_tokens=False).ids[:n + STEPS - 1]
            if len(seq) != n + STEPS - 1 or tuple(seq[:64]) in prefixes:
                continue
            leading, following = seq[:n], seq[n:]
            tail_positions = [i for i, value in enumerate(seq) if value in tails]
            new_windows = set(bounded.windows(seq))
            if (not any(i < n for i in tail_positions) or not any(i >= n for i in tail_positions)
                    or not seen_windows.isdisjoint(new_windows)):
                continue
            cases[str(n)] = {"id": key, "host": host, "prompt": leading, "continuation": following,
                             "tail_positions": tail_positions}
            tested.add(key)
            seen_windows.update(new_windows)
            seen_hosts.add(host)
            break
        else:
            raise ValueError(f"No independent native {n}-token document with actual two-parent rows")
    paths = [Path(__file__), Path(matched.__file__), quality_path, decisions, selection_path, source, old_burst_path,
             earlier_path, ROOT / "construction.json", args.rms_binary, tokenizer_path,
             Path("src/drydistill/olmo3_rank8_slot_prefill.py"), Path("src/drydistill/olmo_paired_parent_runtime.py"),
             Path("src/drydistill/olmo3_slot_shared_rms_rope.py"),
             Path("src/drydistill/olmo3_embedded_prefill_graph.py")]
    if args.domain == "c4":
        paths.extend(cold.earlier.C4_PROVENANCE)
    plan = {"domain": args.domain, "gpu": args.gpu, "cases": cases, "models": models,
            "quality": quality, "steps": STEPS, "sha256": sources | {str(f): sha256(f) for f in paths},
            "orders": [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)],
            "scope": "Independent real B1 prompt lengths below the native sliding window, identical synthetic-ID "
                     "warmup and embedded-body native SDPA CUDA graphs. Original same-weight native eager proof "
                     "covers fixed and free 32 logits with native prefix/final K/V. Teacher and student receive "
                     "identical graph boundaries and both baseline and exact CTA RMS/RoPE. Rank8 removes two "
                     "separate short rank sum launches with the installed ATen FP32 reduction tree. Symmetric "
                     "external timing nodes are profiled separately after clean request timing."}
    plan = json.loads(json.dumps(plan))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan)
    return plan


class Variant:
    def __init__(self, original, seed, scope):
        self.original = original
        self.model = original.model
        self.decode = original.decode
        self.scope = scope
        self.graph, self.cost = measure_graph_creation(self.model, seed, scope)

    def embed(self, cpu):
        sparse = self.original.eager.sparse
        if sparse is None:
            return self.model.get_input_embeddings()(matched.prior.common.upload(cpu, self.model.device))
        return sparse(cpu)

    def prefill(self, cpu):
        self.graph.hidden.copy_(self.embed(cpu))
        self.graph.graph.replay()
        return self.graph.output

    def measure(self, cpu, suffix):
        return timing(self.model, self.prefill, self.decode, cpu, suffix)


class Profile:
    """Capture phase markers separately from the clean request timing runs."""

    def __init__(self, model):
        self.model = model
        self.events = {}

    def mark(self, name):
        if name not in self.events:
            self.events[name] = torch.cuda.Event(enable_timing=True, external=True)
        self.events[name].record()

    @contextmanager
    def active(self, scope):
        mapping = {}
        linear = torch.nn.functional.linear
        fused = SharedRMSRoPE.__call__

        def measured_linear(hidden, weight, *args, **kwargs):
            label = mapping.get(weight.data_ptr())
            if label is not None:
                self.mark((label, "start"))
            out = linear(hidden, weight, *args, **kwargs)
            if label is not None:
                self.mark((label, "end"))
            return out

        layer = [0]

        def mark_q(i):
            def prehook(*_):
                layer[0] = i
                self.mark((i, "q"))
            return prehook

        def finish(kernel, *args, **kwargs):
            i = layer[0]
            self.mark((i, "rms_start"))
            fused(kernel, *args, **kwargs)
            self.mark((i, "rms_end"))

        with ExitStack() as stack:
            stack.enter_context(scope())
            for i, block in enumerate(self.model.model.layers):
                attention = block.self_attn
                mapping[attention.q_proj.weight.data_ptr()] = (i, "gemm_q")
                mapping[attention.k_proj.weight.data_ptr()] = (i, "gemm_k")
                stack.callback(attention.q_proj.register_forward_pre_hook(mark_q(i)).remove)
                stack.callback(attention.v_proj.register_forward_pre_hook(lambda *_, i=i: self.mark((i, "v"))).remove)
                stack.callback(block.mlp.register_forward_pre_hook(lambda *_, i=i: self.mark((i, "mlp"))).remove)
            stack.callback(self.model.register_forward_pre_hook(lambda *_: self.mark("core")).remove)
            stack.callback(self.model.model.norm.register_forward_pre_hook(lambda *_: self.mark("norm")).remove)
            stack.callback(self.model.lm_head.register_forward_pre_hook(lambda *_: self.mark("head")).remove)
            stack.enter_context(patch.object(torch.nn.functional, "linear", measured_linear))
            stack.enter_context(patch.object(SharedRMSRoPE, "__call__", finish))
            yield

    def phases(self, end):
        def span(a, b):
            return self.events[a].elapsed_time(self.events[b])

        layers = []
        for i in range(len(self.model.model.layers)):
            q = span(((i, "gemm_q"), "start"), ((i, "gemm_q"), "end"))
            k = span(((i, "gemm_k"), "start"), ((i, "gemm_k"), "end"))
            qk = span((i, "q"), (i, "v"))
            rms = span((i, "rms_start"), (i, "rms_end")) if (i, "rms_start") in self.events else 0.0
            following = (i + 1, "q") if i + 1 < len(self.model.model.layers) else "norm"
            layers.append({"q_gemm_ms": q, "k_gemm_ms": k, "qk_total_ms": qk,
                           "qk_residual_ms": qk - q - k - rms, "cta_norm_rope_ms": rms,
                           "attention_other_ms": span((i, "v"), (i, "mlp")),
                           "ffn_residual_ms": span((i, "mlp"), following)})
        totals = {key: sum(row[key] for row in layers) for key in layers[0]}
        totals.update(graph_to_first_q_ms=span("core", (0, "q")), final_norm_ms=span("norm", "head"),
                      head_and_tail_ms=self.events["head"].elapsed_time(end))
        return totals, layers


def phase_run(base, seed, cpu, scope, reference):
    profile = Profile(base.model)
    graph = Variant(base, seed, lambda: profile.active(scope))
    result = graph.prefill(cpu)
    if (not serving.bitwise(result.logits.cpu().contiguous(), reference["logits"][0].contiguous())
            or cache_sha(result.past_key_values) != reference["prefix_cache"]):
        raise ValueError("An instrumented graph changed its native logits or occupied K/V")
    rows = []
    for _ in range(4):
        start, prepared, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        graph.graph.hidden.copy_(graph.embed(cpu))
        prepared.record()
        t0 = perf_counter()
        graph.graph.graph.replay()
        launch_us = 1e6 * (perf_counter() - t0)
        end.record()
        end.synchronize()
        totals, layers = profile.phases(end)
        totals.update(embedding_upload_and_copy_ms=start.elapsed_time(prepared), graph_gpu_ms=prepared.elapsed_time(end),
                      graph_launch_us=launch_us)
        rows.append({"totals": totals, "layers": layers})
    return {"rows": rows, "medians": {key: median(r["totals"][key] for r in rows) for key in rows[0]["totals"]}}


def summarize(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = [("teacher_cta", "teacher_original"), ("student_cta", "student_original"),
             ("student_rank8", "student_cta"), ("student_rank8", "student_original")]
    pairs += [(a, b) for a in ARMS if a.startswith("student") for b in ARMS if b.startswith("teacher")]
    result = {}
    for key in METRICS:
        values = {arm: [r["arms"][arm][key] for r in rows] for arm in ARMS}
        result[key] = {"median": {a: median(v) for a, v in values.items()},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                           for a, b in pairs if min(values[b]) > 0}}
    return result


@torch.inference_mode()
def run(args):
    plan = freeze(args)
    if args.plan_only:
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
            raise RuntimeError(f"GPU {args.gpu} is no longer exclusively measuring this process")

    exclusive()
    models = {}
    for role, m in plan["models"].items():
        for f, digest in m["sha256"].items():
            if sha256(Path(m["path"]) / f) != digest:
                raise ValueError(f"Original qualification hash changed for {role}/{f}")
        models[role] = matched.Weight("teacher" if role == "teacher" else matched.CANDIDATE, m, device)
    kernel = SharedRMSRoPE(args.rms_binary, device, cooperative=True)
    if not kernel.supported:
        raise ValueError("The control requires the exact H100 CTA implementation")
    print(args.domain, "two original quality-qualified weight files verified", owner, flush=True)
    with ExitStack() as live:
        live.callback(pynvml.nvmlShutdown)
        for weight in models.values():
            live.enter_context(olmo_layer_rope(weight.model))
        for tag, case in sorted(plan["cases"].items(), key=lambda kv: int(kv[0])):
            output = args.output / tag
            output.mkdir(exist_ok=True)
            complete = output / "outcome.json"
            if complete.exists():
                if any(sha256(output / f) != h for f, h in read(complete)["pins"].items()):
                    raise ValueError("Completed position evidence changed before resume")
                continue
            n = int(tag)
            cpu = torch.tensor([case["prompt"]], dtype=torch.long, pin_memory=True)
            ids = matched.prior.common.upload(cpu, device)
            suffix = torch.tensor(case["continuation"], device=device).reshape(STEPS - 1, 1, 1)
            seed_cpu = torch.ones(cpu.shape, dtype=torch.long, pin_memory=True)
            seed = matched.prior.common.upload(seed_cpu, device)
            bases = {role: matched.Graph(w, cpu, seed_cpu) for role, w in models.items()}
            runtimes = {role: SharedSlotPrefillRotary(w.model, kernel, dense=role == "teacher")
                        for role, w in models.items()}
            rank = Rank8SlotPrefillRotary(models["student"].model, kernel)
            policy = {f"{r}_original": base for r, base in bases.items()}
            policy |= {f"{r}_cta": Variant(bases[r], seed, runtime.active) for r, runtime in runtimes.items()}
            policy["student_rank8"] = Variant(bases["student"], seed, rank.active)
            for runtime in (*runtimes.values(), rank):
                if runtime.fused_calls != len(runtime.pairs) * 3:
                    raise ValueError("Capture did not cover all 32 layers with the exact CTA policy")

            proofs = {}
            references = {}
            expected = {}
            for role, w in models.items():
                proofs[role] = {}
                for mode, forced in (("fixed", suffix), ("free", None)):
                    w.install(False)
                    reference = matched.prior.native_trace(w.model, ids, forced)
                    if mode == "fixed":
                        references[role] = reference
                    w.install(True)
                    for arm in (a for a in ARMS if a.startswith(role + "_")):
                        current = trace(w.model, policy[arm].prefill, bases[role].decode, cpu, forced)
                        proof = parity_trace(reference, current)
                        if not matched.proof_ok(proof, 1, n):
                            save(output / "failed_parity.json", {"arm": arm, "mode": mode, "proof": proof})
                            raise ValueError(f"Original native BF16 or occupied K/V changed at {role}/{arm}/{n}/{mode}")
                        proofs[role].setdefault(arm, {})[mode] = proof
                        if mode == "fixed":
                            expected[arm] = proof["old_ids"]
                    save(output / "parity.json", proofs)
            print(args.domain, n, "all arms native exact", flush=True)
            rounds_path = output / "rounds.json"
            rows = read(rounds_path) if rounds_path.exists() else []
            if any(row["order"] != plan["orders"][i] or set(row["arms"]) != set(ARMS) for i, row in enumerate(rows)):
                raise ValueError("Existing timing rounds differ from the frozen schedule")
            if len(rows) < len(plan["orders"]):
                for arm in ARMS:
                    policy[arm].measure(cpu, suffix)
            for order in plan["orders"][len(rows):]:
                records = {}
                for arm in order:
                    exclusive()
                    result = policy[arm].measure(cpu, suffix)
                    exclusive()
                    if result["ids"] != expected[arm]:
                        raise ValueError("A measured request changed its native outputs")
                    records[arm] = result
                rows.append({"order": order, "arms": records, "exclusive_pid": owner[0]})
                save(rounds_path, rows)
            save(output / "result.json", summarize(rows))
            profiles = {}
            for arm, scope in (("teacher_original", models["teacher"].scope),
                               ("student_original", models["student"].scope),
                               ("teacher_cta", runtimes["teacher"].active),
                               ("student_cta", runtimes["student"].active),
                               ("student_rank8", rank.active)):
                role = arm.split("_")[0]
                exclusive()
                profiles[arm] = phase_run(bases[role], seed, cpu, scope, references[role])
                exclusive()
                save(output / "profile.json", profiles)
            names = ("parity.json", "rounds.json", "result.json", "profile.json")
            save(complete, {"exact": True, "pins": {name: sha256(output / name) for name in names}})
            print(args.domain, n, "clean paired request and marked phases complete", flush=True)
            del policy, bases, runtimes, rank, profiles, references
            gc.collect()
            torch.cuda.empty_cache()
    protocol = args.output / "protocol.json"
    save(args.output / "outcome.json", {"exact": True, "protocol_sha256": sha256(protocol),
                                       "cases": {n: sha256(args.output / n / "outcome.json") for n in plan["cases"]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(LENGTHS), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rms-binary", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
