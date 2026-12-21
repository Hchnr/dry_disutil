"""Measure the fixed B2 KV handoff with and without an attached prefill writer."""

import argparse
import fcntl
import json
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

import bench_olmo_paired_parent_b2_kv_arena as arena
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, trace
from drydistill.compact_olmo3_b2 import CompactOlmo3B2Pairs
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_dynamic_native import CapturedOlmo3NativeB2Prefill
from drydistill.olmo3_b2_kv_arena import CapturedOlmo3B2ArenaDecode
from drydistill.olmo3_b2_shared_prefix_storage import CapturedOlmo3B2AttachedDecode, CapturedOlmo3B2AttachedPrefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.qwen_vocab_subspace_runtime import cache_tensors, without_eos


old = arena.baseline
ROOT = old.current.ROOT / "matched_b2_shared_prefix_storage"
LOCK = ROOT / "protocol.json"
KEYS = tuple((role, mode) for role in old.ROLES for mode in ("seed_copy", "attached"))
PROFILE_ORDERS = [[(i + j) % 4 for j in range(4)] for i in range(4)]
PROFILE_ORDERS += [order[::-1] for order in PROFILE_ORDERS]


def freeze():
    inherited = arena.lock()
    files = (Path(__file__), arena.LOCK, Path(arena.__file__), Path("src/drydistill/olmo3_b2_shared_prefix_storage.py"))
    plan = inherited | {"source_protocol_sha256": sha256(arena.LOCK),
                        "source_sha256": inherited["source_sha256"] | {str(p): sha256(p) for p in files},
                        "arms": [list(k) for k in KEYS], "profile_orders": PROFILE_ORDERS,
                        "only_runtime_change": "Share the exact active KV storage between prefill and the already "
                                               "validated retained-length decode arena. Both paths retain original "
                                               "SDPA, projections, readout, inputs and delivery, plus exact proof.",
                        "timing": "Repeat the same frozen 24 four-arm rotations. The primary benchmark uses "
                                  "the unchanged whole-request timing code. Then perform eight separate balanced "
                                  "profile rotations with events immediately around KV handoff and graph replay, "
                                  "checking delivered IDs for each instrumented request."}
    if LOCK.exists():
        if old.prior.read(LOCK) != plan:
            raise ValueError("The prefill and decode handoff lock changed")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        save(LOCK, plan)
    return plan


class HandoffGraph(old.previous.Graph):
    def __init__(self, weight, cpu, seed, policy, *, attached):
        self.w = weight
        self.model = weight.model
        self.w.install(True)
        self.embed = None if weight.fast is None else old.prior.PairedParentSparsePrefill(weight.embedding, cpu.shape)
        scope = nullcontext
        if weight.fast is not None:
            if policy != "short_rank_b2":
                raise ValueError("Expected the existing exact compact B2 execution policy")
            self.compact = CompactOlmo3B2Pairs(self.model, short_rank=True, paired_prefill=True)
            scope = self.compact.active
        device = self.model.device
        torch.cuda.synchronize(device)
        t0 = perf_counter()
        allocated = torch.cuda.memory_allocated(device)
        example = old.prior.common.upload(seed, device)
        if attached:
            self.decode = CapturedOlmo3B2AttachedDecode(self.model, example, old.current.STEPS - 1, scope)
            self.prefill_graph = CapturedOlmo3B2AttachedPrefill(self.model, example, scope, self.decode.seed_tensors)
            self.decode.bind_prefill(self.prefill_graph)
        else:
            self.prefill_graph = CapturedOlmo3NativeB2Prefill(self.model, example, scope)
            self.decode = CapturedOlmo3B2ArenaDecode(self.model, example, old.current.STEPS - 1, scope)
        torch.cuda.synchronize(device)
        self.creation = {"ms": (perf_counter() - t0) * 1000,
                         "allocated_bytes": torch.cuda.memory_allocated(device) - allocated}


def proof(weights, graphs, cpu, suffix, length):
    reverse = cpu.flip(0).contiguous().pin_memory()
    inputs = (("forced", cpu, suffix), ("foreign_forced", reverse, suffix.flip(1).contiguous()),
              ("free_reentered", cpu, None))
    evidence = {arena.name(arm): {} for arm in KEYS}
    for role, weight in weights.items():
        for stage, prefix, forced in inputs:
            weight.install(False)
            expected = old.prior.native_trace(weight.model, old.prior.common.upload(prefix, weight.model.device), forced)
            weight.install(True)
            for arm, graph in graphs.items():
                if arm[0] != role:
                    continue
                evidence[arena.name(arm)][stage] = parity_trace(expected, trace(weight.model, graph.prefill,
                                                                               graph.decode, prefix, forced))
    exact = all(old.current.proof_ok(x, 2, length) for record in evidence.values() for x in record.values())
    return exact, evidence


def handoff_sample(graph, tokens, suffix, attached, expected):
    device = graph.model.device
    start, staged, replayed = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    prefill = graph.prefill(tokens)
    first = without_eos(prefill.logits, graph.model.config.eos_token_id)
    initial_ids = first.flatten().tolist()
    decode = graph.decode
    start.record()
    t0 = perf_counter()
    if attached:
        if prefill.past_key_values is not decode.prefill_cache:
            raise ValueError("Unexpected nonaliased handoff")
    else:
        for stored, observed in zip(decode.seed_tensors, cache_tensors(prefill.past_key_values), strict=True):
            for dst, src in zip(stored, observed, strict=True):
                if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != device:
                    raise ValueError("Unexpected seed copy geometry")
                dst.copy_(src)
    t1 = perf_counter()
    staged.record()
    decode.first.copy_(first)
    decode.greedy.fill_(False)
    decode.forced.copy_(suffix)
    decode.graph.replay()
    replayed.record()
    ids = initial_ids + decode.decoded.flatten().tolist()
    if ids != expected:
        raise ValueError("A counterbalanced diagnostic request did not preserve delivery")
    return {"seed_cpu_enqueue_ms": (t1 - t0) * 1000, "seed_cuda_ms": start.elapsed_time(staged),
            "decode_after_seed_cuda_ms": staged.elapsed_time(replayed), "ids": ids}


def phase_profile(plan, graphs, evidence, cpu, suffix, folder):
    rows = []
    for order in plan["profile_orders"]:
        row = {"order": [arena.name(KEYS[x]) for x in order]}
        for ix in order:
            arm = KEYS[ix]
            k = arena.name(arm)
            row[k] = handoff_sample(graphs[arm], cpu, suffix, arm[-1] == "attached", evidence[k]["forced"]["old_ids"])
        rows.append(row)
    fields = ("seed_cpu_enqueue_ms", "seed_cuda_ms", "decode_after_seed_cuda_ms")
    values = {arena.name(arm): {k: median(x[arena.name(arm)][k] for x in rows) for k in fields} for arm in KEYS}
    save(folder / "handoff_profile.json", {"protocol_sha256": sha256(LOCK), "seed_median_ms": values, "rounds": rows})
    return values


@torch.inference_mode()
def run(plan, index):
    output = ROOT / f"engineering_gpu{index}"
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease_path.open("r+") as lease, patch.object(old, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = old.snapshot()
        if gpu["memory.free"] < plan["minimum_free_mib"]:
            raise RuntimeError("Not enough free capacity for two checkpoints and four graph pairs")
        output.mkdir(exist_ok=False)
        old.validate(old.freeze())
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        weights = {r: old.current.Weight(r, plan["models"][r], device) for r in old.ROLES}
        cpu, suffix = old.current.tensor_inputs(plan["case"], 2, device)
        seed = cpu.flip(0).contiguous().pin_memory()
        with ExitStack() as scope:
            for weight in weights.values():
                scope.enter_context(olmo_layer_rope(weight.model))
            graphs = {a: HandoffGraph(weights[a[0]], cpu, seed, plan["policy"], attached=a[1] == "attached") for a in KEYS}
            passed, evidence = proof(weights, graphs, cpu, suffix, plan["case"]["length"])
            report = {"protocol_sha256": sha256(LOCK), "gpu_before_load": gpu, "bitwise_gate": passed,
                      "proof": evidence, "capture": {arena.name(k): g.creation for k, g in graphs.items()},
                      "gpu_before_timing": old.snapshot(), "processes_before_timing": old.processes()}
            save(output / "result.json", report)
            print("bitwise", passed, {k: [s["exact_positions"] for s in modes.values()] for k, modes in evidence.items()}, flush=True)
            if passed:
                with patch.object(arena, "KEYS", KEYS):
                    report["timing"] = arena.measure(plan, graphs, evidence, cpu, suffix, output, index)
                save(output / "result.json", report)
                report["phase_profile"] = phase_profile(plan, graphs, evidence, cpu, suffix, output)
                report["phase_profile_sha256"] = sha256(output / "handoff_profile.json")
                print("whole request", {k: v["wall_ms"] for k, v in report["timing"]["paired"].items()}, flush=True)
                print("handoff stage", report["phase_profile"], flush=True)
            report["gpu_after"] = old.snapshot()
            report["processes_after"] = old.processes()
            save(output / "result.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", choices=(5, 6), type=int, default=5)
    args = parser.parse_args()
    frozen = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(frozen, args.device)
