"""Fresh B2x1280 timing for the shared-storage Pad64 OLMo candidate."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import random
from pathlib import Path
from time import monotonic, sleep, time_ns
from unittest.mock import patch

import bench_olmo_b2_aliased_k_padding as shared
import bench_olmo_b2_padded_k_runtime as padded
import numpy as np
import pynvml as nvml
import torch
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_padded_k_alias import CompactOlmo3AliasedKPrefillPairs, prepare_compact_k_backing
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

old, current, prior = padded.old, padded.current, padded.prior
anchor = padded.anchor
ROOT = padded.ROOT / "shared_fresh_paired"
LOCK = ROOT / "protocol.json"
ROLES = ("teacher", "original", "grouped")
STAGES = ("ttft_ms", "wall_ms", "ttft_cuda_ms", "cuda_ms", "decode_wall_ms", "decode_cuda_ms")
SEED = 202612192006
MIN_SENSITIVITY_BLOCKS = 8
BLOCK_PAUSE_SECONDS = 1.2
NAMESPACE = "olmo-shared-pad64-fresh-paired-v1"


def select(origin):
    excluded, windows, archives = current.known_runtime_inputs()
    case_archives = (padded.inherited.LOCK, padded.inherited.scalar.LOCK, prior.LOCK, old.LOCK,
                     current.ROOT / "matched_b2_rms_long_requests/protocol.json",
                     current.ROOT / "matched_b2_pg19_confirmation/protocol.json",
                     current.ROOT / "matched_b2_rms_scalar_write/protocol.json")
    sources = [origin["cases"], origin["documents"]]
    for path in set(case_archives):
        data = current.prior.read(path)
        sources.append(data.get("cases", {"inherited": data["case"]} if "case" in data else {}))
        archives[str(path)] = sha256(path)
    for source in sources:
        for case in source.values():
            for row in (case["requests"] if isinstance(case, dict) else case):
                excluded.add(row["id"])
                windows.update(prior.windows(row["ids"]))
    tok = Tokenizer.from_file(str(Path(origin["models"]["teacher"]["path"]) / "tokenizer.json"))
    docs = current.prior.read(prior.C4_LOCK)
    manifest = current.prior.read(prior.PG_MANIFEST)["wiki_pg19_test"]
    current.prior.verify(current.PG, manifest["sha256"])
    populations = {"c4": docs["fresh_c4"]["records"] + docs["previous_c4"]["records"],
                   "pg19": list(read_jsonl(current.PG))}
    tail_ids = set(current.prior.read(current.prior.ROOT / "plan.json")["selected_ids"])
    results = {}
    for cohort, pool in populations.items():
        rows, families = [], set()
        for row in sorted(pool, key=lambda r: hashlib.sha256(f"{NAMESPACE}/{cohort}/{r['id']}".encode()).digest()):
            if row["id"] in excluded:
                continue
            source = ({"host": row["host"], "text_sha256": row["text_sha256"]} if cohort == "c4"
                      else manifest["books"][row["id"]])
            family = source["host" if cohort == "c4" else "source"]
            ids = (row.get("ids") or tok.encode(row["text"], add_special_tokens=False).ids)[:padded.LENGTH + current.STEPS - 1]
            prefix_hits = [i for i, x in enumerate(ids[:padded.LENGTH]) if x in tail_ids]
            suffix_hits = [i for i, x in enumerate(ids[padded.LENGTH:], padded.LENGTH) if x in tail_ids]
            fragments = set(prior.windows(ids))
            if (family in families or not prefix_hits or not suffix_hits
                    or len(ids) != padded.LENGTH + current.STEPS - 1 or not fragments.isdisjoint(windows)):
                continue
            rows.append({"id": row["id"], "ids": ids, "source": source, "prefix_tail_positions": prefix_hits,
                         "suffix_tail_positions": suffix_hits})
            families.add(family)
            windows.update(fragments)
            if len(rows) == 2:
                break
        if len(rows) != 2:
            raise ValueError(f"Expected two fresh independent {cohort} requests")
        results[cohort] = {"length": padded.LENGTH, "requests": rows}
    return results, archives


def freeze():
    if LOCK.exists():
        plan = current.prior.read(LOCK)
        for path, digest in plan["sources_sha256"].items():
            current.prior.verify(Path(path), digest)
        return plan
    parent = padded.freeze()
    cases, archives = select(parent)
    rng = random.Random(SEED)
    pairs = list(itertools.permutations(ROLES)) * 4
    blocks = [{"kind": "real", "order": list(p + p[::-1])} for p in pairs]
    blocks += [{"kind": "sham", "order": list(s)} for s in ("ABBA", "BAAB")] * 4
    warmup = [{"kind": "real", "order": list(p + p[::-1])} for p in (ROLES, ROLES[::-1])]
    rng.shuffle(blocks)
    paths = (Path(__file__), shared.LOCK, Path(shared.__file__), padded.LOCK, Path(padded.__file__),
             Path("src/drydistill/olmo3_b2_padded_k.py"), Path("src/drydistill/olmo3_b2_padded_k_alias.py"),
             padded.ROOT / "pg19_gpu5/result.json", prior.C4_LOCK, prior.PG_MANIFEST, current.PG)
    plan = {"sources_sha256": parent["sources_sha256"] | archives | {str(p): sha256(p) for p in paths},
            "prior_shared_sha256": sha256(shared.LOCK), "devices": {"c4": 3, "pg19": 5},
            "models": parent["models"], "cases": cases, "rounds": blocks, "warmup": warmup,
            "readiness": parent["readiness"], "policy": parent["policy"], "delivery": parent["delivery"],
            "stages": list(STAGES), "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
            "full_request_upper_limit_percent": 5, "preblock_pause_seconds": BLOCK_PAUSE_SECONDS,
            "minimum_sensitivity_blocks": MIN_SENSITIVITY_BLOCKS, "known_quality_guard": parent["quality_guard"],
            "scope": "Equal native SDPA graph, layered RoPE and K/V handoff on dense teacher, bitwise "
                     "original student, and shared-storage approximate Pad64. Repeat two fresh real B2x1280 "
                     "cases with 24 randomized palindromes, all 6 permutations appearing 4 times, and 8 "
                     "counterbalanced same-teacher sham blocks. Keep original low-interference readiness "
                     "criterion under held lease. Each block begins with a 1.2 s no-request window. "
                     "Log foreign per-process SM samples and whole-card load there and continuously during "
                     "the run; the predeclared quiet-like subset is pre-window whole-card max <= 20% with "
                     "no observed foreign SM sample above 20%. This subset is descriptive even if original "
                     "readiness fails. Compare all blocks primary and use circular four-block bootstrap "
                     "as a separate time-correlation sensitivity. Verify the prior PG free divergence only "
                     "after fresh timing, reuse the replay graph with old token IDs."}
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, plan)
    return plan


def sm_preblock(index, plan):
    handle = nvml.nvmlDeviceGetHandleByIndex(index)
    start = time_ns() // 1000
    values = []
    for _ in range(3):
        sleep(plan["preblock_pause_seconds"] / 3)
        util = nvml.nvmlDeviceGetUtilizationRates(handle)
        values.append({"gpu_sm": int(util.gpu), "memory": int(util.memory), "time_epoch_us": time_ns() // 1000})
    try:
        process = nvml.nvmlDeviceGetProcessUtilization(handle, start)
        process = [{"pid": s.pid, "time_epoch_us": s.timeStamp, "sm_percent": int(s.smUtil)}
                   for s in process if s.pid != os.getpid()]
        supported = True
    except nvml.NVMLError_NotFound:
        process, supported = [], True
    except nvml.NVMLError:
        process, supported = [], False
    quiet_like = supported and max(v["gpu_sm"] for v in values) <= 20 and all(v["sm_percent"] <= 20 for v in process)
    return {"start_epoch_us": start, "device": values, "foreign_process": process, "quiet_like": quiet_like,
            "nvml_process_query_available": supported}


def summary(rows, plan):
    def statistics(field, b, a, sample, moving):
        label_values = [np.array([np.mean([x[field] for x in r["requests"] if x["label"] == tag])
                                  for r in sample]) for tag in (a, b)]
        difference = label_values[1] - label_values[0]
        ratio = 100 * difference / label_values[0]
        count = len(sample)
        rng = np.random.default_rng(plan["bootstrap_seed"])
        if moving:
            starts = rng.integers(count, size=(plan["bootstrap_replicates"], (count + 3) // 4))
            draw = ((starts[:, :, None] + np.arange(4)) % count).reshape(plan["bootstrap_replicates"], -1)[:, :count]
        else:
            draw = rng.integers(count, size=(plan["bootstrap_replicates"], count))
        return {"paired_median_percent": float(np.median(ratio)),
                "paired_95_percent": np.quantile(np.median(ratio[draw], axis=1), [.025, .975]).tolist(),
                "mean_difference_ms": float(difference.mean()),
                "mean_difference_ci95_ms": np.quantile(difference[draw].mean(1), [.025, .975]).tolist()}

    full = {"real": [x for x in rows if x["kind"] == "real"], "sham": [x for x in rows if x["kind"] == "sham"]}
    results = {}
    for a, b, kind in (("teacher", "grouped", "real"), ("original", "grouped", "real"), ("teacher", "original", "real"),
                       ("A", "B", "sham")):
        blocks = full[kind]
        reduced = [r for r in blocks if r["preblock"]["quiet_like"]]
        output = {"blocks": len(blocks), "prewindow_quiet_like_blocks": len(reduced)}
        for field in plan["stages"]:
            v = statistics(field, b, a, blocks, False)
            v["moving_four_block_ci95_percent"] = statistics(field, b, a, blocks, True)["paired_95_percent"]
            if len(reduced) >= plan["minimum_sensitivity_blocks"]:
                v["quiet_like_pre_window"] = statistics(field, b, a, reduced, False)
            output[field] = v
        results[f"{b}_vs_{a}"] = output
    return results


def time_requests(graphs, case, proof, plan, index, output):
    cpu, forced = case
    raw = output / "blocks.jsonl"
    rows = []
    expected = {r: p["forced"]["new_ids"] for r, p in proof.items()}
    nvml.nvmlInit()
    try:
        with raw.open("x") as file, padded.inherited.process_samples(index, output / "nvml_process_samples.jsonl"):
            for i, block in enumerate(plan["warmup"] + plan["rounds"]):
                trace = {"kind": block["kind"], "order": block["order"], "requests": [], "preblock": sm_preblock(index, plan)}
                for label in block["order"]:
                    role = "teacher" if block["kind"] == "sham" else label
                    start = monotonic()
                    value = graphs[role].measure(cpu, forced)
                    if value["ids"] != expected[role]:
                        raise ValueError("Measured graph did not reproduce its own forced delivery")
                    trace["requests"].append({"role": role, "label": label, "begin_monotonic": start,
                                              "end_monotonic": monotonic(), **value,
                                              "decode_wall_ms": value["wall_ms"] - value["ttft_ms"],
                                              "decode_cuda_ms": value["cuda_ms"] - value["ttft_cuda_ms"]})
                if i >= len(plan["warmup"]):
                    rows.append(trace)
                    file.write(json.dumps(trace, allow_nan=False) + "\n")
                    file.flush()
                    if len(rows) % 8 == 0:
                        print("paired blocks", len(rows), "/", len(plan["rounds"]), flush=True)
    finally:
        nvml.nvmlShutdown()
    return {"contrasts": summary(rows, plan), "raw_sha256": sha256(raw),
            "nvml_sha256": sha256(output / "nvml_process_samples.jsonl"), "own_pid": os.getpid()}


def reproduce_previous_pg(graphs, original, device):
    cpu, _ = current.tensor_inputs(original["cases"]["pg19"], 2, device)
    prior_result = current.prior.read(padded.ROOT / "pg19_gpu5/result.json")
    traces = {name: anchor.trace(g.model, g.prefill, g.decode, cpu, None)
              for name, g in graphs.items() if name in ("original", "grouped")}
    receipt = {}
    for name, v in traces.items():
        was = prior_result["precision"][name]["free"]
        receipt[name] = {"same_archived_ids": v["ids"].flatten().tolist() == was["new_ids"],
                         "same_archived_prefix_cache": v["prefix_cache"] == [tuple(x) for x in was["cache_sha256"]["prefix_cache"]["graph"]],
                         "same_archived_final_cache": v["final_cache"] == [tuple(x) for x in was["cache_sha256"]["final_cache"]["graph"]]}
    agreement = (traces["original"]["ids"] == traces["grouped"]["ids"]).reshape(-1, 2)
    return {"archive": sha256(padded.ROOT / "pg19_gpu5/result.json"), "verification": receipt,
            "matching_prefix_length": [int(row.int().cumprod(0).sum()) for row in agreement.T],
            "matching_ids": int(agreement.sum())}


@torch.inference_mode()
def run(plan, cohort, index):
    out = ROOT / f"{cohort}_gpu{index}"
    lock = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lock.open("r+") as lease, patch.object(old, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        with patch.object(old, "LOCK", LOCK):
            ready = old.readiness(out / "readiness.json", plan["readiness"])
        if ready["minimum_free_mib"] < plan["readiness"]["minimum_free_mib"] or any(
            x["name"] != "NVIDIA H100 80GB HBM3" for x in ready["samples"]
        ):
            raise RuntimeError("Require the original H100 class and memory headroom")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        verified = old.validate(old.freeze())
        teachers = current.Weight("teacher", plan["models"]["teacher"], device)
        s = shared.FreshWeight(old.ROLES[1], plan["models"][old.ROLES[1]], device)
        torch.cuda.synchronize(device)
        start = torch.cuda.memory_allocated(device)
        before = shared.active_allocations(device)
        backing, storage = prepare_compact_k_backing(s.model)
        torch.cuda.synchronize(device)
        after = shared.active_allocations(device)
        increase = torch.cuda.memory_allocated(device) - start
        new_ids = {r["shared_storage_pointer"] for r in storage}
        old_ids = {r["original_storage_pointer"] for r in storage}
        if (len(new_ids) != len(storage) or (old_ids - new_ids) & after.keys()
                or not all(r["param_and_runtime_share_storage"] for r in storage)):
            raise ValueError("Padded K appears to duplicate the original allocation")
        logical = sum(r["new_storage_bytes"] - r["original_storage_bytes"] for r in storage)
        actual = sum(after[r["shared_storage_pointer"]]["size"] - before[r["original_storage_pointer"]]["size"] for r in storage)
        runtime = CompactOlmo3AliasedKPrefillPairs(s.model, backing)
        cpu, suffix = current.tensor_inputs(plan["cases"][cohort], 2, device)
        mirror = cpu.flip(0).contiguous().pin_memory()
        with olmo_layer_rope(teachers.model), olmo_layer_rope(s.model):
            graphs = {"teacher": anchor.HandoffGraph(teachers, cpu, mirror, plan["policy"], attached=True)}
            with patch.object(anchor, "CompactOlmo3B2Pairs", CompactOlmo3RMSScalarWritePairs):
                graphs["original"] = anchor.HandoffGraph(s, cpu, mirror, plan["policy"], attached=True)
            with patch.object(anchor, "CompactOlmo3B2Pairs", return_value=runtime):
                graphs["grouped"] = anchor.HandoffGraph(s, cpu, mirror, plan["policy"], attached=True)
            good, proof, differences = padded.equivalence(graphs, cpu, mirror, suffix, padded.LENGTH)
            result = {"protocol_sha256": sha256(LOCK), "cohort": cohort, "gpu": index,
                      "prior_readiness_qualified": ready["eligible"], "valid_for_timing": good,
                      "proof": proof, "approximate_comparisons": differences,
                      "parameter_count": sum(v.numel() for v in s.model.parameters()), "storage": storage,
                      "logical_k_memory_extra_bytes": logical, "allocator_k_memory_extra_bytes": actual,
                      "actual_device_extra_bytes": increase, "weight_files_verified": verified["verified_model_files"],
                      "capture": {r: g.creation for r, g in graphs.items()}, "processes_at_start": old.processes()}
            save(out / "result.json", result)
            print("pre-timing guard", good, "readiness", ready["eligible"], "single allocation", logical, actual, increase, flush=True)
            if good:
                result["timing"] = time_requests(graphs, (cpu, suffix), proof, plan, index, out)
                full = result["timing"]["contrasts"]["grouped_vs_teacher"]["wall_ms"]
                result["full_request_relative_upper_at_most_5"] = full["paired_95_percent"][1] <= plan["full_request_upper_limit_percent"]
                result["original_readiness_and_upper_gate"] = ready["eligible"] and result["full_request_relative_upper_at_most_5"]
                save(out / "result.json", result)
                print("full", full, flush=True)
            if cohort == "pg19":
                result["old_pg_replay_after_new_timing"] = reproduce_previous_pg(graphs, padded.freeze(), device)
                print("old PG reproduction", result["old_pg_replay_after_new_timing"], flush=True)
            result["gpu_after"] = old.snapshot()
            save(out / "result.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    cli.add_argument("--device", choices=(3, 5, 6), type=int)
    args = cli.parse_args()
    protocol = freeze()
    print("protocol", sha256(LOCK), {k: [r["id"] for r in x["requests"]] for k, x in protocol["cases"].items()}, flush=True)
    if args.action == "run":
        run(protocol, args.cohort, args.device if args.device is not None else protocol["devices"][args.cohort])
