"""Measure a fixed B2 request under shared load with counterbalanced and sham blocks."""

import argparse
import fcntl
import json
import os
import random
import subprocess
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import confirm_olmo_paired_parent_b2_low_interference as strict
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope


REPORT = strict.current.ROOT / "matched_b2_pg19_shared_load"
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "result.json"
GPU = 5
SEED = 202612191533
REF, CANDIDATE = strict.ROLES
STAGE_KEYS = ("wall_ms", "ttft_ms", "decode_wall_ms", "cuda_ms", "ttft_cuda_ms", "decode_cuda_ms")


def freeze():
    if LOCK.exists():
        plan = strict.prior.read(LOCK)
        for p, digest in plan["pins"].items():
            strict.prior.verify(Path(p), digest)
        return plan
    prior = strict.freeze()
    last = strict.REPORT / "attempt_02/readiness.json"
    readiness = strict.prior.read(last)
    if readiness["protocol_sha256"] != sha256(strict.LOCK) or readiness["eligible"]:
        raise ValueError("The separate shared-load diagnostic expects a named failed low-interference sampling run")
    paths = (Path(__file__), strict.LOCK, Path(strict.__file__), strict.previous.LOCK, strict.previous.OUT,
             strict.VALIDATION, strict.REPORT / "attempt_01/readiness.json", last)
    orders = [("real", "ABBA")] * 10 + [("real", "BAAB")] * 10 + [("sham", "ABBA")] * 4 + [("sham", "BAAB")] * 4
    random.Random(SEED).shuffle(orders)
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = {"pins": prior["sources_sha256"] | {str(p): sha256(p) for p in paths},
            "source_protocol_sha256": sha256(strict.LOCK), "gpu": GPU, "case": prior["case"],
            "models": prior["models"], "policy": prior["policy"], "stages": list(STAGE_KEYS),
            "bootstrap_replicates": 10000, "bootstrap_seed": SEED, "rounds": orders,
            "warmup": [("real", "ABBA"), ("real", "BAAB")], "minimum_free_mib": 34 * 1024,
            "precision": prior["precision"],
            "delivery": prior["delivery"],
            "metric": "One block averages its two observations per label. Report block-paired mean absolute "
                      "difference and median percent ratio with bootstrap at block level. The absolute wall "
                      "difference is the sum of its TTFT and bulk decode differences up to FP roundoff.",
            "sham": "Both labels of a sham block execute the exact same resident teacher graph and input so that "
                    "their difference estimates measurement drift under the real external contention. "
                    "Sham blocks stay separate in analysis and cannot establish model equivalence.",
            "scope": "Descriptive diagnosis at shared H100 load. No +5% claim or transfer to the original "
                     "quiet-card gate; only one fixed independent B2 PG-19 batch and its forced delivery."}
    save(LOCK, plan)
    return plan


def summary(rows, plan):
    output = {}
    for kind in ("real", "sham"):
        blocks = [x for x in rows if x["kind"] == kind]
        rng = np.random.default_rng(plan["bootstrap_seed"])
        draws = rng.integers(len(blocks), size=(plan["bootstrap_replicates"], len(blocks)))
        results = {"blocks": len(blocks), "order_count": {k: sum(b["order"] == k for b in blocks) for k in ("ABBA", "BAAB")}}
        for key in plan["stages"]:
            labels = [np.array([np.mean([v[key] for v in x["observations"] if v["label"] == y]) for x in blocks])
                      for y in ("A", "B")]
            difference = labels[1] - labels[0]
            ratio = 100 * difference / labels[0]
            results[key] = {"block_mean_A_ms": float(labels[0].mean()), "block_mean_B_ms": float(labels[1].mean()),
                            "mean_B_minus_A_ms": float(difference.mean()),
                            "mean_difference_ci95_ms": np.quantile(difference[draws].mean(1), [.025, .975]).tolist(),
                            "median_relative_B_minus_A_percent": float(np.median(ratio)),
                            "median_relative_ci95_percent": np.quantile(np.median(ratio[draws], axis=1), [.025, .975]).tolist(),
                            "min_max_block_ratio_percent": [float(ratio.min()), float(ratio.max())]}
        output[kind] = results
    return output


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def timed(graphs, cpu, suffix, proof, plan):
    report_pid = os.getpid()
    device = str(GPU)
    all_csv = REPORT / "gpu_timing.csv"
    raw_pmon = REPORT / "process_timing.log"
    blocks = REPORT / "blocks.jsonl"
    metrics = ("timestamp,index,uuid,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw,clocks.sm")
    rows = []
    with all_csv.open("x") as gpu_log, raw_pmon.open("x") as process_log, blocks.open("x") as data, ExitStack() as scope:
        jobs = [scope.enter_context(subprocess.Popen(cmd, stdout=dest, stderr=subprocess.STDOUT, text=True))
                for cmd, dest in ((["stdbuf", "-oL", "nvidia-smi", "-i", device, f"--query-gpu={metrics}",
                                    "--format=csv,noheader,nounits", "-l", "1"], gpu_log),
                                  (["stdbuf", "-oL", "nvidia-smi", "pmon", "-i", device, "-s", "um", "-d", "1", "-o", "DT"], process_log))]
        for process in jobs:
            scope.callback(process.terminate)
        for i, (kind, order) in enumerate(plan["warmup"] + plan["rounds"]):
            block = {"kind": kind, "order": order, "index_including_warmup": i, "UTC_start": now(),
                     "benchmark_pid": report_pid, "observations": []}
            for label in order:
                role = REF if kind == "sham" or label == "A" else CANDIDATE
                start_utc, start = now(), monotonic()
                item = graphs[role].measure(cpu, suffix)
                if item["ids"] != proof[role]["forced"]["old_ids"]:
                    raise ValueError("A timed replay changed the ID sequence checked against same-weight eager")
                block["observations"].append({"label": label, "role": role, "UTC_start": start_utc,
                                              "UTC_end": now(), "monotonic_start": start,
                                              "monotonic_end": monotonic(), **item,
                                              "decode_wall_ms": item["wall_ms"] - item["ttft_ms"],
                                              "decode_cuda_ms": item["cuda_ms"] - item["ttft_cuda_ms"]})
            if i >= len(plan["warmup"]):
                rows.append(block)
                data.write(json.dumps(block, allow_nan=False) + "\n")
                data.flush()
            if len(rows) and len(rows) % 7 == 0:
                print("blocks", len(rows), "/", len(plan["rounds"]), flush=True)
    out = summary(rows, plan)
    out["raw_sha256"] = {p.name: sha256(p) for p in (all_csv, raw_pmon, blocks)}
    return out


@torch.inference_mode()
def run(plan):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    with strict.LEASE.open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = strict.snapshot()
        if before["memory.free"] < plan["minimum_free_mib"]:
            raise RuntimeError("The shared card cannot hold both weight arms and graph arenas")
        strict.validate(strict.freeze())
        device = torch.device(f"cuda:{GPU}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        weights = {role: strict.current.Weight(role, plan["models"][role], device) for role in strict.ROLES}
        cpu, forced = strict.current.tensor_inputs(plan["case"], 2, device)
        flipped_cpu = cpu.flip(0).contiguous().pin_memory()
        flipped_forced = forced.flip(1).contiguous()
        with ExitStack() as scope:
            for w in weights.values():
                scope.enter_context(olmo_layer_rope(w.model))
            graphs = {role: strict.previous.Graph(w, cpu, flipped_cpu, plan["policy"]) for role, w in weights.items()}
            inputs = (("forced", cpu, forced), ("foreign_forced", flipped_cpu, flipped_forced),
                      ("free_reentered", cpu, None))
            proof = {role: {key: g.check(x, y) for key, x, y in inputs} for role, g in graphs.items()}
            qualified = all(strict.current.proof_ok(q, 2, plan["case"]["length"])
                            for arm in proof.values() for q in arm.values())
            out = {"protocol_sha256": sha256(LOCK), "bitwise_qualified": qualified, "proof": proof,
                   "gpu_before_model_load": before, "gpu_before_timing": strict.snapshot(),
                   "processes_before_timing": strict.processes(),
                   "creation": {role: g.creation for role, g in graphs.items()}}
            save(RESULT, out)
            print("bitwise", qualified, flush=True)
            if qualified:
                out["timing"] = timed(graphs, cpu, forced, proof, plan)
                print("shared-load timing", out["timing"]["real"]["wall_ms"], flush=True)
            out["gpu_end"] = strict.snapshot()
            out["processes_end"] = strict.processes()
            save(RESULT, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan)
