"""Independent 1280-token B2 confirmation for the exact OLMo RMS scalar path."""

import argparse
import fcntl
import hashlib
import json
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event, Thread
from time import time_ns
from unittest.mock import patch

import pynvml as nvml
import torch
from tokenizers import Tokenizer

import bench_olmo_b2_rms_scalar_write as scalar
import diagnose_olmo_paired_parent_b2_shared_load as matched
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope


old, current, earlier = scalar.old, scalar.current, scalar.prior
ROOT = current.ROOT / "matched_b2_rms_long_requests"
LOCK = ROOT / "protocol.json"
LENGTH = 1280
SEED = 202612191727
DEVICES = {"c4": 3, "pg19": 5}


def cases(anchor):
    excluded, seen, sources = current.known_runtime_inputs()
    archived = (old.freeze()["case"]["requests"]
                + [r for case in earlier.freeze()["cases"].values() for r in case["requests"]]
                + [r for case in anchor["cases"].values() for r in case["requests"]])
    for row in archived:
        excluded.add(row["id"])
        seen.update(earlier.windows(row["ids"]))
    tok = Tokenizer.from_file(str(Path(anchor["models"]["teacher"]["path"]) / "tokenizer.json"))
    compressed = set(current.prior.read(current.prior.ROOT / "plan.json")["selected_ids"])
    c4 = current.prior.read(earlier.C4_LOCK)
    pg = current.prior.read(earlier.PG_MANIFEST)["wiki_pg19_test"]
    current.prior.verify(current.PG, pg["sha256"])
    populations = {"c4": c4["fresh_c4"]["records"] + c4["previous_c4"]["records"],
                   "pg19": list(read_jsonl(current.PG))}
    result = {}
    for kind, population in populations.items():
        found = []
        order = sorted(population, key=lambda x: hashlib.sha256(f"olmo-b2-long-v1/{kind}/{x['id']}".encode()).digest())
        for row in order:
            if row["id"] in excluded or (kind == "c4" and any(r["source"]["host"] == row["host"] for r in found)):
                continue
            ids = (row.get("ids") or tok.encode(row["text"], add_special_tokens=False).ids)[:LENGTH + current.STEPS - 1]
            fragments = set(earlier.windows(ids))
            prefix = [i for i, t in enumerate(ids[:LENGTH]) if t in compressed]
            suffix = [i for i, t in enumerate(ids[LENGTH:], LENGTH) if t in compressed]
            if len(ids) != LENGTH + current.STEPS - 1 or not prefix or not suffix or not fragments.isdisjoint(seen):
                continue
            source = (pg["books"][row["id"]] if kind == "pg19" else
                      {"host": row["host"], "text_sha256": row["text_sha256"]})
            found.append({"id": row["id"], "ids": ids, "prefix_tail_positions": prefix, "suffix_tail_positions": suffix,
                          "source": source})
            seen.update(fragments)
            if len(found) == 2:
                break
        if len(found) != 2:
            raise ValueError(f"Expected two disjoint untimed {kind} contexts with genuine compressed rows")
        result[kind] = {"length": LENGTH, "requests": found}
    return result, sources, sorted(excluded)


def freeze():
    if LOCK.exists():
        plan = current.prior.read(LOCK)
        for p, digest in plan["sources_sha256"].items():
            current.prior.verify(Path(p), digest)
        return plan
    scalar_plan = scalar.freeze()
    prior = old.freeze()
    requests, archives, excluded = cases(scalar_plan)
    order = [("real", "ABBA")] * 12 + [("real", "BAAB")] * 12 + [("sham", "ABBA")] * 4 + [("sham", "BAAB")] * 4
    random.Random(SEED).shuffle(order)
    files = (Path(__file__), Path(scalar.__file__), Path(matched.__file__), scalar.LOCK, old.LOCK,
             earlier.C4_LOCK, earlier.PG_MANIFEST, current.PG, current.prior.ROOT / "plan.json")
    paths = scalar_plan["source_sha256"] | archives | {str(p): sha256(p) for p in files}
    plan = {"sources_sha256": paths, "source_protocol_sha256": sha256(scalar.LOCK),
            "cases": requests, "known_excluded_ids": excluded, "models": prior["models"], "policy": prior["policy"],
            "assigned_gpus": DEVICES, "stages": list(matched.STAGE_KEYS), "rounds": order,
            "warmup": [("real", "ABBA"), ("real", "BAAB")], "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
            "readiness": prior["readiness"], "upper_gate_percent": prior["full_request_teacher_ci95_upper_limit"],
            "precision": prior["precision"], "delivery": prior["delivery"],
            "runtime": "Compare equally captured native B2 SDPA, shared prefix storage and active-length arenas. "
                       "Student uses the already validated fused RMS scalar path; teacher uses its own dense math.",
            "timing": "48 measured requests per real arm, counterbalanced in 24 ABBA/BAAB blocks. Interleave "
                      "eight same-teacher sham blocks. Preserve the existing original readiness rule. Record "
                      "both the interval threshold and whether the device was eligible for quiet measurement."}
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, plan)
    return plan


@contextmanager
def process_samples(device_index, output):
    """Record resident and active competing GPU processes without using a CUDA context."""
    stop = Event()

    def observe():
        with output.open("x") as file:
            seen = set()
            nvml.nvmlInit()
            try:
                gpu = nvml.nvmlDeviceGetHandleByIndex(device_index)
                while not stop.is_set():
                    stamp = time_ns() // 1000
                    resident = {label: [p.pid for p in query(gpu)] for label, query in
                                (("compute", nvml.nvmlDeviceGetComputeRunningProcesses),
                                 ("graphics", nvml.nvmlDeviceGetGraphicsRunningProcesses))}
                    try:
                        values = nvml.nvmlDeviceGetProcessUtilization(gpu, stamp - 3_000_000)
                    except nvml.NVMLError_NotFound:
                        values = []
                    usage = []
                    for value in values:
                        key = value.pid, value.timeStamp
                        if key not in seen:
                            seen.add(key)
                            usage.append({"pid": value.pid, "sample_epoch_us": value.timeStamp, "sm_percent": value.smUtil})
                    file.write(json.dumps({"time_epoch_us": stamp, "resident": resident, "usage": usage}) + "\n")
                    file.flush()
                    stop.wait(1.)
            except nvml.NVMLError as error:
                file.write(json.dumps({"nvml_error": str(error)}) + "\n")
            finally:
                nvml.nvmlShutdown()

    thread = Thread(target=observe, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


@torch.inference_mode()
def run(plan, cohort, index):
    out = ROOT / f"{cohort}_gpu{index}"
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease_path.open("r+") as lease, patch.object(old, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        old.validate(old.freeze())
        with patch.object(old, "LOCK", LOCK):
            state = old.readiness(out / "readiness.json", plan["readiness"])
        if any(x["name"] != "NVIDIA H100 80GB HBM3" for x in state["samples"]):
            raise ValueError("Expected the original H100 80GB device class")
        load_snapshot = old.snapshot()
        if load_snapshot["memory.free"] < plan["readiness"]["minimum_free_mib"]:
            raise RuntimeError("Insufficient same-card capacity for two checkpoints and the shared arenas")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        weights = {r: current.Weight(r, plan["models"][r], device) for r in old.ROLES}
        case = plan["cases"][cohort]
        cpu, suffix = current.tensor_inputs(case, 2, device)
        reversed_cpu = cpu.flip(0).contiguous().pin_memory()
        reversed_suffix = suffix.flip(1).contiguous()
        with ExitStack() as scope:
            for w in weights.values():
                scope.enter_context(olmo_layer_rope(w.model))
            graphs = {old.ROLES[0]: earlier.anchor.HandoffGraph(weights[old.ROLES[0]], cpu, reversed_cpu,
                                                               plan["policy"], attached=True)}
            with patch.object(earlier.anchor, "CompactOlmo3B2Pairs", CompactOlmo3RMSScalarWritePairs):
                graphs[old.ROLES[1]] = earlier.anchor.HandoffGraph(weights[old.ROLES[1]], cpu, reversed_cpu,
                                                                  plan["policy"], attached=True)
            states = (("forced", cpu, suffix), ("foreign_forced", reversed_cpu, reversed_suffix),
                      ("free_reentered", cpu, None))
            evidence = {role: {name: g.check(x, y) for name, x, y in states} for role, g in graphs.items()}
            passed = all(current.proof_ok(x, 2, LENGTH) for arm in evidence.values() for x in arm.values())
            result = {"protocol_sha256": sha256(LOCK), "readiness_sha256": sha256(out / "readiness.json"),
                      "cohort": cohort, "gpu": index, "readiness_qualified": state["eligible"],
                      "bitwise_gate": passed, "proof": evidence, "gpu_before_load": load_snapshot,
                      "processes_before_timing": old.processes(), "capture": {r: g.creation for r, g in graphs.items()}}
            save(out / "result.json", result)
            print("bitwise", passed, {r: [v["exact_positions"] for v in a.values()] for r, a in evidence.items()}, flush=True)
            if passed:
                monitor = out / "nvml_process_samples.jsonl"
                with process_samples(index, monitor), patch.multiple(matched, GPU=index, REPORT=out):
                    result["timing"] = matched.timed(graphs, cpu, suffix, evidence, plan)
                whole = result["timing"]["real"]["wall_ms"]
                result["upper_at_most_five_percent"] = whole["median_relative_ci95_percent"][1] <= plan["upper_gate_percent"]
                result["nvml_process_samples_sha256"] = sha256(monitor)
                print("request", whole, flush=True)
            result["gpu_after"] = old.snapshot()
            result["processes_after"] = old.processes()
            save(out / "result.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=tuple(DEVICES), default="c4")
    cli.add_argument("--device", type=int, choices=(3, 5, 6))
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), {k: [r["id"] for r in v["requests"]] for k, v in plan["cases"].items()}, flush=True)
    if args.action == "run":
        run(plan, args.cohort, args.device if args.device is not None else DEVICES[args.cohort])
