"""Compare native DynamicCache and an in-place arena with identical active SDPA lengths."""

import argparse
import fcntl
import json
import random
import subprocess
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

import confirm_olmo_paired_parent_b2_low_interference as baseline
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, trace
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_kv_arena import CapturedOlmo3B2ArenaDecode
from drydistill.olmo_rope import olmo_layer_rope


ROOT = baseline.current.ROOT / "matched_b2_pg19_kv_arena"
LOCK = ROOT / "protocol.json"
ROLES = baseline.ROLES
KEYS = tuple((role, name) for role in ROLES for name in ("dynamic", "arena"))
ORDERS = list(permutations(range(len(KEYS))))
FIELDS = ("wall_ms", "cuda_ms", "ttft_ms", "ttft_cuda_ms", "decode_ms_per_token", "decode_cuda_ms_per_token")
BOOTSTRAP = {"replicates": 10000, "seed": 202612191601}
random.Random(BOOTSTRAP["seed"]).shuffle(ORDERS)


def lock():
    old = baseline.freeze()
    paths = (Path(__file__), Path(baseline.__file__), baseline.LOCK, baseline.VALIDATION,
             Path("src/drydistill/olmo3_b2_kv_arena.py"), Path("scripts/probe_olmo_b2_two_h100.py"))
    plan = {"source_sha256": old["sources_sha256"] | {str(p): sha256(p) for p in paths},
            "baseline_protocol_sha256": sha256(baseline.LOCK), "models": old["models"], "case": old["case"],
            "policy": old["policy"], "arms": [list(k) for k in KEYS], "round_orders": [list(r) for r in ORDERS],
            "bootstrap": BOOTSTRAP, "precision": old["precision"], "delivery": old["delivery"], "metrics": list(FIELDS),
            "minimum_free_mib": 40 * 1024,
            "device_scope": "Engineering trial with concurrent-load telemetry. The low-interference device trials "
                            "in this directory record their unchanged independent qualification separately.",
            "only_runtime_change": "Swap the native dynamic decode append for active-length strided KV views over a "
                                   "fixed allocation. Same native SDPA, original B2 embedding and Q/K math, full "
                                   "prefill and whole decode CUDA graphs and output buffers in all four arms.",
            "timing": "One complete resident four-arm rotation per permutation. Include two separate warmups. "
                      "Bootstrap the 24 matched rotations by block. Timing requires same-weight stock eager parity "
                      "on each arm; capture allocation and request transient memory are separate metrics."}
    if LOCK.exists():
        if baseline.prior.read(LOCK) != plan:
            raise ValueError("The frozen engineering comparison changed")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        save(LOCK, plan)
    return plan


def name(arm):
    return "_".join(arm)


def audit(weights, graphs, cpu, suffix, length):
    reversed_cpu = cpu.flip(0).contiguous().pin_memory()
    inputs = (("forced", cpu, suffix), ("foreign_forced", reversed_cpu, suffix.flip(1).contiguous()),
              ("free_reentered", cpu, None))
    all_proof = {}
    for role, weight in weights.items():
        for stage, tokens, fixed in inputs:
            weight.install(False)
            eager = baseline.prior.native_trace(weight.model, baseline.prior.common.upload(tokens, weight.model.device), fixed)
            weight.install(True)
            for arm in ((role, "dynamic"), (role, "arena")):
                graph = graphs[arm]
                proof = parity_trace(eager, trace(weight.model, graph.prefill, graph.decode, tokens, fixed))
                all_proof.setdefault(name(arm), {})[stage] = proof
    passed = all(baseline.current.proof_ok(p, 2, length) for arm in all_proof.values() for p in arm.values())
    return passed, all_proof


def summarize(rows, plan):
    arms = [tuple(k) for k in plan["arms"]]
    rng = np.random.default_rng(plan["bootstrap"]["seed"])
    draws = rng.integers(len(rows), size=(plan["bootstrap"]["replicates"], len(rows)))
    numbers = {name(a): {k: np.array([r[name(a)][k] for r in rows]) for k in plan["metrics"]} for a in arms}
    contrasts = [(a, b) for a, b in ((arms[1], arms[0]), (arms[3], arms[2]), (arms[3], arms[1]), (arms[2], arms[0]))]
    changes = {}
    for a, b in contrasts:
        relative = {k: ((numbers[name(a)][k] - numbers[name(b)][k]) / numbers[name(b)][k]) * 100 for k in plan["metrics"]}
        changes[f"{name(a)}_vs_{name(b)}"] = {
            k: {"median_percent": float(np.median(x)),
                "paired_ci95_percent": np.quantile(np.median(x[draws], axis=-1), [.025, .975]).tolist()}
            for k, x in relative.items()}
    medians = {a: {k: float(np.median(x)) for k, x in v.items()} for a, v in numbers.items()}
    return {"paired": changes, "medians_ms": medians}


def measure(plan, graphs, proof, cpu, suffix, output, index):
    orders = plan["round_orders"]
    rows = []
    columns = "timestamp,index,memory.free,utilization.gpu,utilization.memory,clocks.sm,power.draw"
    raw = output / "rounds.jsonl"
    telemetry = output / "gpu.csv"
    with telemetry.open("x") as gpu, raw.open("x") as records, subprocess.Popen(
        ["stdbuf", "-oL", "nvidia-smi", "-i", str(index), f"--query-gpu={columns}",
         "--format=csv,noheader,nounits", "-l", "1"], stdout=gpu, stderr=subprocess.STDOUT, text=True
    ) as observer:
        try:
            for i, order in enumerate([orders[0], orders[-1], *orders]):
                row = {"order": [name(KEYS[k]) for k in order], "monotonic_start": monotonic()}
                for k in order:
                    arm = KEYS[k]
                    timing = graphs[arm].measure(cpu, suffix)
                    if timing["ids"] != proof[name(arm)]["forced"]["old_ids"]:
                        raise ValueError("The delivered timed IDs differ from the original per-arm eager proof")
                    row[name(arm)] = timing
                row["monotonic_end"] = monotonic()
                if i >= 2:
                    rows.append(row)
                    records.write(json.dumps(row, allow_nan=False) + "\n")
                    records.flush()
                if rows and len(rows) % 8 == 0:
                    print("rounds", len(rows), "/", len(orders), flush=True)
        finally:
            observer.terminate()
    return summarize(rows, plan) | {"raw_sha256": {p.name: sha256(p) for p in (raw, telemetry)}}


@torch.inference_mode()
def run(plan, index):
    output = ROOT / f"engineering_gpu{index}"
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease_path.open("r+") as lease, patch.object(baseline, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = baseline.snapshot()
        if gpu["memory.free"] < plan["minimum_free_mib"]:
            raise RuntimeError("Insufficient host-card capacity for the four resident CUDA graphs")
        output.mkdir(exist_ok=False)
        baseline.validate(baseline.freeze())
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        weights = {r: baseline.current.Weight(r, plan["models"][r], device) for r in ROLES}
        cpu, suffix = baseline.current.tensor_inputs(plan["case"], 2, device)
        seed = cpu.flip(0).contiguous().pin_memory()
        with ExitStack() as scope:
            for weight in weights.values():
                scope.enter_context(olmo_layer_rope(weight.model))
            graphs = {}
            for role in ROLES:
                graphs[role, "dynamic"] = baseline.previous.Graph(weights[role], cpu, seed, plan["policy"])
                with patch.object(baseline.previous, "CapturedOlmo3NativeB2Decode", CapturedOlmo3B2ArenaDecode):
                    graphs[role, "arena"] = baseline.previous.Graph(weights[role], cpu, seed, plan["policy"])
            passes, proof = audit(weights, graphs, cpu, suffix, plan["case"]["length"])
            result = {"protocol_sha256": sha256(LOCK), "bitwise_gate": passes, "proof": proof,
                      "gpu_before_load": gpu, "gpu_before_timing": baseline.snapshot(),
                      "processes_before_timing": baseline.processes(),
                      "capture": {name(k): graph.creation for k, graph in graphs.items()}}
            save(output / "result.json", result)
            print("bitwise", passes, {k: [x["exact_positions"] for x in v.values()] for k, v in proof.items()}, flush=True)
            if passes:
                result["timing"] = measure(plan, graphs, proof, cpu, suffix, output, index)
                for key, v in result["timing"]["paired"].items():
                    print(key, v["wall_ms"], v["decode_ms_per_token"], flush=True)
            result["gpu_after"] = baseline.snapshot()
            result["processes_after"] = baseline.processes()
            save(output / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", choices=(5, 6), type=int, default=5)
    args = parser.parse_args()
    plan = lock()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.device)
