"""Confirm the fixed rank-384 OLMo student on independent dual PG-19 requests."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import random
import subprocess
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import monotonic, sleep

import torch
from tokenizers import Tokenizer

import bench_olmo_paired_parent_real_attention_b2_graph as previous
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

current = previous.current
prior = current.prior
REPORT = current.ROOT / "matched_b2_pg19_confirmation"
LOCK = REPORT / "protocol.json"
VALIDATION = REPORT / "source_validation.json"
LEASE = Path("/tmp/dry_disutil_20261218/cuda5.lease")
MANIFEST = Path("data/pg19_long/manifest.json")
ROLES = ("teacher", current.CANDIDATE)
GPU = 5
PREFIX = 640
SEED = 2026121905
POLICY = "short_rank_b2"
READINESS = {"samples": 24, "period_seconds": 1, "minimum_free_mib": 34 * 1024,
             "maximum_median_gpu_percent": 10, "maximum_p90_gpu_percent": 20}
GPU_FIELDS = ("timestamp", "index", "uuid", "name", "memory.total", "memory.used", "memory.free",
              "utilization.gpu", "utilization.memory", "power.draw", "clocks.sm")


def windows(ids, size=64):
    return (tuple(ids[i:i + size]) for i in range(len(ids) - size + 1))


def choose_cases(plan, manifest):
    known_ids, prefixes, archives = current.known_runtime_inputs()
    for old_case in plan["cases"].values():
        for row in old_case["requests"]:
            known_ids.add(row["id"])
            prefixes.update(windows(row["ids"]))
    vocab = set(prior.read(prior.ROOT / "plan.json")["selected_ids"])
    tok = Tokenizer.from_file(str(Path(plan["models"]["teacher"]["path"]) / "tokenizer.json"))
    rows = list(read_jsonl(current.PG))
    if {row["id"] for row in rows} != set(manifest["books"]) or len(rows) != manifest["items"]:
        raise ValueError("PG-19 excerpt IDs do not match the pinned book provenance")
    records = []
    for row in sorted(rows, key=lambda r: hashlib.sha256(f"olmo3/pg19-b2-confirm-v1/{r['id']}".encode()).digest()):
        if row["id"] in known_ids:
            continue
        ids = tok.encode(row["text"], add_special_tokens=False).ids[:PREFIX + current.STEPS - 1]
        current_windows = set(windows(ids))
        if len(ids) != PREFIX + current.STEPS - 1 or not current_windows.isdisjoint(prefixes):
            continue
        prefix_tail = [i for i, t in enumerate(ids[:PREFIX]) if t in vocab]
        suffix_tail = [i for i, t in enumerate(ids[PREFIX:], PREFIX) if t in vocab]
        if not prefix_tail or not suffix_tail:
            continue
        records.append({"id": row["id"], "ids": ids, "book": manifest["books"][row["id"]],
                        "prefix_tail_positions": prefix_tail, "suffix_tail_positions": suffix_tail})
        prefixes.update(current_windows)
        known_ids.add(row["id"])
        if len(records) == 2:
            break
    if len(records) != 2:
        raise ValueError("Expected two distinct PG-19 books and real compressed inputs")
    return {"length": PREFIX, "requests": records}, archives, sorted(known_ids - {r["id"] for r in records})


def freeze():
    if LOCK.exists():
        plan = prior.read(LOCK)
        for path, digest in plan["sources_sha256"].items():
            prior.verify(Path(path), digest)
        return plan
    prior.verify(previous.LOCK, "78bb5f216c5808de86997eef578e139b4c7504642da27e91b532ccb19387ee25")
    prior.verify(previous.OUT, "cb1b0ab7c81767b481c544815ee9192fb3a03f84e5fd215302df9b26e3c6bb69")
    old = previous.freeze()
    manifest = prior.read(MANIFEST)["wiki_pg19_test"]
    prior.verify(current.PG, manifest["sha256"])
    case, archives, exclude = choose_cases(old, manifest)
    paths = (Path(__file__), MANIFEST, current.PG, previous.LOCK, previous.OUT,
             prior.ROOT / "plan.json", current.ROOT / "construction.json", current.ROOT / "quality.json")
    sources = old["sources_sha256"] | archives | {str(p): sha256(p) for p in paths}
    rng = random.Random(SEED)
    orders = []
    for _ in range(12):
        block = [list(ROLES), list(reversed(ROLES))] * 2
        rng.shuffle(block)
        orders.extend(block)
    REPORT.mkdir(parents=True, exist_ok=True)
    return prior.seal(LOCK, {
        "models": {role: old["models"][role] for role in ROLES}, "case": case,
        "source": manifest["source"], "source_file_list_sha256": manifest["source_sha256"],
        "sources_sha256": sources, "known_excluded_ids": exclude, "readiness": READINESS,
        "policy": POLICY, "gpu": GPU, "seed": SEED, "batch": 2, "incremental_steps": current.STEPS - 1,
        "pair_orders": orders, "warmup_orders": [list(ROLES), list(reversed(ROLES))],
        "metrics": list(current.METRICS), "bootstrap": {"replicates": 10000, "seed": SEED},
        "full_request_teacher_ci95_upper_limit": 5.0,
        "precision": old["precision"],
        "delivery": "Synchronized two first IDs, then bulk delivery of both 31-step forced continuations",
        "interpretation": "Readiness assesses background before model loading. Whole-graph timing collects "
                          "concurrent GPU and resident process samples; new processes and load changes stay visible. "
                          "Technical repetitions are not independent additional input batches.",
    })


def validate(plan):
    verified = {}
    for model in plan["models"].values():
        for name, digest in model["sha256"].items():
            path = Path(model["path"]) / name
            prior.verify(path, digest)
            verified[str(path)] = {"sha256": digest, "bytes": path.stat().st_size}
    result = {"protocol_sha256": sha256(LOCK), "verified_model_files": verified,
              "verified_nonmodel_sources": len(plan["sources_sha256"])}
    if not VALIDATION.exists():
        save(VALIDATION, result)
    return result


def smi(field_kind, fields):
    cmd = ["nvidia-smi", "-i", str(GPU), f"--query-{field_kind}={','.join(fields)}", "--format=csv,noheader,nounits"]
    return list(csv.reader(subprocess.check_output(cmd, text=True, timeout=5).splitlines(), skipinitialspace=True))


def snapshot():
    row, = smi("gpu", GPU_FIELDS)
    result = dict(zip(GPU_FIELDS, row, strict=True))
    for key, value in tuple(result.items()):
        if key not in {"timestamp", "uuid", "name"}:
            result[key] = float(value.strip()) if key == "power.draw" else int(value.strip())
    result["local_monotonic_seconds"] = monotonic()
    return result


def processes():
    fields = ("pid", "process_name", "used_gpu_memory")
    return [dict(zip(fields, row, strict=True)) for row in smi("compute-apps", fields)]


def readiness(path, rule):
    before = processes()
    samples = []
    start = monotonic()
    for i in range(rule["samples"]):
        sleep(max(0, start + i * rule["period_seconds"] - monotonic()))
        samples.append(snapshot())
    utilization = sorted(row["utilization.gpu"] for row in samples)
    minimum_free = min(row["memory.free"] for row in samples)
    p90 = utilization[math.ceil(.9 * len(utilization)) - 1]
    eligible = (minimum_free >= rule["minimum_free_mib"]
                and median(utilization) <= rule["maximum_median_gpu_percent"]
                and p90 <= rule["maximum_p90_gpu_percent"])
    state = {"protocol_sha256": sha256(LOCK), "rule": rule, "eligible": eligible,
             "minimum_free_mib": minimum_free, "gpu_percent_min": utilization[0],
             "gpu_percent_median": median(utilization), "gpu_percent_p90_nearest_rank": p90,
             "gpu_percent_max": utilization[-1], "processes_before": before, "processes_after": processes(),
             "samples": samples}
    save(path, state)
    print("readiness", eligible, minimum_free, median(utilization), p90, flush=True)
    return state


def time_pairs(graphs, cpu, forced, proof, plan, telemetry):
    rounds = []
    timed_ids = {role: proof[role]["forced"]["old_ids"] for role in ROLES}
    with telemetry.open("x") as log, subprocess.Popen(
        ["nvidia-smi", "pmon", "-i", str(GPU), "-s", "um", "-d", "1", "-o", "DT"],
        stdout=log, stderr=subprocess.STDOUT, text=True,
    ) as observer:
        try:
            warmup = plan["warmup_orders"]
            for i, order in enumerate(warmup + plan["pair_orders"]):
                row = {"order": order, "local_monotonic_start_seconds": monotonic()}
                for role in order:
                    row[role] = graphs[role].measure(cpu, forced)
                    if row[role]["ids"] != timed_ids[role]:
                        raise ValueError(f"{role} produced a timed ID different from its own native proof")
                row["local_monotonic_end_seconds"] = monotonic()
                if i >= len(warmup):
                    rounds.append(row)
        finally:
            observer.terminate()
    return {"rounds": rounds, **current.summarize(rounds, ROLES, plan)}


@torch.inference_mode()
def run(plan, root, readiness_state):
    device = torch.device(f"cuda:{GPU}")
    torch.cuda.set_device(device)
    free = torch.cuda.mem_get_info(device)[0]
    if free < plan["readiness"]["minimum_free_mib"] * 2**20:
        raise RuntimeError(f"GPU5 free capacity changed after readiness to {free / 2**20:.1f} MiB")
    torch.use_deterministic_algorithms(True)
    out = root / "result.json"
    weights = {role: current.Weight(role, plan["models"][role], device) for role in ROLES}
    case = plan["case"]
    cpu, forced = current.tensor_inputs(case, 2, device)
    reversed_cpu = cpu.flip(0).contiguous().pin_memory()
    reversed_forced = forced.flip(1).contiguous()
    with ExitStack() as scope:
        for w in weights.values():
            scope.enter_context(olmo_layer_rope(w.model))
        graphs = {role: previous.Graph(w, cpu, reversed_cpu, plan["policy"]) for role, w in weights.items()}
        inputs = (("forced", cpu, forced), ("foreign_forced", reversed_cpu, reversed_forced),
                  ("free_reentered", cpu, None))
        proof = {role: {key: g.check(x, y) for key, x, y in inputs} for role, g in graphs.items()}
        qualified = all(current.proof_ok(q, 2, case["length"]) for arm in proof.values() for q in arm.values())
        result = {"protocol_sha256": sha256(LOCK), "readiness_sha256": sha256(root / "readiness.json"),
                  "gpu": readiness_state["samples"][0]["uuid"], "qualified": qualified, "proof": proof,
                  "capture": {role: g.creation for role, g in graphs.items()},
                  "storage": {role: prior.row_storage(w.model) for role, w in weights.items()},
                  "before_timing": snapshot(), "processes_before_timing": processes()}
        save(out, result)
        print("bitwise gate", qualified, flush=True)
        if qualified:
            result["timing"] = time_pairs(graphs, cpu, forced, proof, plan, root / "process_telemetry.log")
            result["measurement_telemetry_sha256"] = sha256(root / "process_telemetry.log")
        result["after_timing"] = snapshot()
        result["processes_after_timing"] = processes()
        save(out, result)


def attempt(plan, output):
    output.mkdir(parents=True, exist_ok=False)
    with LEASE.open("r+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            save(output / "readiness.json", {"protocol_sha256": sha256(LOCK), "eligible": False, "lease_busy": True})
            return
        state = readiness(output / "readiness.json", plan["readiness"])
        if state["eligible"]:
            validate(plan)
            run(plan, output, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "validate", "attempt"))
    parser.add_argument("--output", type=Path, default=REPORT / "attempt_01")
    args = parser.parse_args()
    plan = freeze()
    if args.action == "validate":
        print(json.dumps(validate(plan)), flush=True)
    elif args.action == "attempt":
        attempt(plan, args.output)
    else:
        print("protocol", sha256(LOCK), [r["id"] for r in plan["case"]["requests"]], flush=True)
