"""Pair native OLMo 2 teacher and one-graph compact student on the original requests."""

import argparse
import gc
import hashlib
import json
import os
import statistics
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from bench_olmo2_qk_pair_graph import CHECKPOINT, LENGTH, QUALITY, WORKSPACE
from bench_olmo2_qk_pair_graph import freeze as student_freeze
from bench_olmo2_qk_pair_graph import measured_request
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_plane_validation import load_checkpoint

from drydistill.compact_projection_pair_graph import CompactQKPairGraphs
from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = Path("reports/query_compact/olmo2_qk_pair_graph")
TEACHER = Path("data/models/olmo2-7b")
ROUNDS = 9
ARMS = ("teacher_native", "student_paired_graph")


def freeze(args):
    primary = json.loads(args.primary.read_text())
    original = REPORT / "plan.json"
    plan, inputs = student_freeze(SimpleNamespace(device=args.device))
    if json.loads(original.read_text()) != plan or primary["freeze_sha256"] != sha256(original):
        raise ValueError("The original three-arm protocol or its receipt changed")
    if len(primary["cases"]) != 4 or "gpu_end" not in primary:
        raise ValueError("Complete the original timing report before starting this follow-up")
    comparisons = [case["relative_percent"]["decode_wall_ms_per_step"]["native"] for case in primary["cases"]]
    if any(item["paired_95ci"][-1] >= 0 for item in comparisons):
        raise ValueError("The primary paired path did not have stable acceleration against native in all four cases")
    quality = json.loads(QUALITY.read_text())
    metadata = quality["frozen_files"]["teacher"]
    for name, entry in metadata.items():
        if sha256(TEACHER / name) != entry["sha256"]:
            raise ValueError(f"The frozen OLMo 2 teacher metadata changed: {name}")
    if metadata["tokenizer.json"]["sha256"] != plan["weights"]["tokenizer.json"]["sha256"]:
        raise ValueError("The two models must share the exact tokenizer")
    source = json.loads((TEACHER / "source.json").read_text())
    shards = {entry["path"]: entry["lfs"] for entry in source["entries"] if entry["path"].endswith(".safetensors")}
    if quality["parameters"]["teacher"] != 7_298_617_344 or len(shards) != 6:
        raise ValueError("Expected the same pinned intact OLMo 2 teacher as the original quality evaluation")
    timing = {key: value for key, value in plan.items()
              if key not in ("micro_calls", "micro_rounds", "micro_layers", "greedy_audit_steps", "exactness")}
    trial = {**timing, "arms": list(ARMS), "timed_rounds": ROUNDS, "warmup_rounds": 1,
             "identity": "Same original prompt and forced continuation IDs across teacher and student, with no requirement for their logits to match",
             "teacher_model": str(TEACHER), "teacher_parameters": quality["parameters"]["teacher"],
             "teacher_metadata": metadata, "teacher_weight_shards": shards, "teacher_revision": source["revision"],
             "parent_result_sha256": sha256(args.primary), "parent_plan_sha256": sha256(original),
             "scope": "all four original prompts and forced decode segments. Both weights and native-vs-paired runtime differ.",
             "followup_code_sha256": sha256(__file__)}
    return trial, inputs


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def compare(rows):
    fields = ("prefill_wall_ms", "decode_wall_ms_per_step", "decode_cuda_ms_per_step", "request_wall_ms", "allocated_peak_delta")
    generator = np.random.default_rng(82_765)
    sampled = generator.integers(0, len(rows), size=(10000, len(rows)))
    table = {}
    for key in fields:
        a, b = (np.array([p["measurements"][arm][key] for p in rows]) for arm in ARMS)
        delta = 100 * (np.median(b[sampled], axis=1) / np.median(a[sampled], axis=1) - 1)
        table[key] = {ARMS[0]: float(statistics.median(a)), ARMS[1]: float(statistics.median(b)),
                      "relative_percent": float(100 * (np.median(b) / np.median(a) - 1)),
                      "paired_95ci": np.quantile(delta, [0.025, 0.975]).tolist()}
    return table


@torch.inference_mode()
def run(args):
    design, inputs = freeze(args)
    if args.plan.exists() and json.loads(args.plan.read_text()) != design:
        raise ValueError("The new paired protocol changed")
    if not args.plan.exists():
        save(args.plan, design)
    if args.freeze_only:
        return
    if args.output.exists() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use a fresh destination and frozen deterministic CUDA workspace")
    if digest(CHECKPOINT / "model.safetensors") != design["weights"]["model.safetensors"]["sha256"]:
        raise ValueError("The compact physical weights changed")
    for name, spec in design["teacher_weight_shards"].items():
        path = TEACHER / name
        if path.stat().st_size != spec["size"] or digest(path) != spec["oid"]:
            raise ValueError(f"The official teacher shard changed: {name}")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    before = gpu_snapshot(device)
    models, resident = {}, {}
    for arm, path, count in zip(ARMS, (TEACHER,CHECKPOINT), (design["teacher_parameters"],design["parameters"]), strict=True):
        used = torch.cuda.memory_allocated(device)
        model = load_checkpoint(path, device)
        torch.cuda.synchronize(device)
        if sum(p.numel() for p in model.parameters()) != count:
            raise ValueError("A paired timing model loaded a different parameter budget")
        resident[arm] = torch.cuda.memory_allocated(device) - used
        models[arm] = model
    report = {"plan_sha256": sha256(args.plan), "gpu_start": before, "resident_model_bytes": resident, "cases": []}
    for batch in design["batch_sizes"]:
        graph = CompactQKPairGraphs(models[ARMS[1]], batch)
        scopes = {ARMS[0]: nullcontext, ARMS[1]: graph.active}
        for name in design["prompts"]:
            prompt, suffix = torch.tensor(inputs[name][:batch], device=device).split((LENGTH[name],design["forced_decode_steps"]), dim=1)
            measurements = []
            for index in range(ROUNDS+1):
                order = ARMS if index % 2 == 0 else ARMS[::-1]
                old = graph.replays
                timings = {arm: measured_request(models[arm], prompt, suffix, scopes[arm], device) for arm in order}
                if graph.replays-old != 32 * design["forced_decode_steps"]:
                    raise ValueError("A timed compact student request fell back to standalone Q/K")
                if index:
                    measurements.append({"order": list(order),"measurements":timings})
            compared=compare(measurements)
            report["cases"].append({"cohort": name, "batch": batch, "rows": measurements, "paired": compared,
                                    "gpu_after": gpu_snapshot(device)})
            save(args.output,report)
            print("Teacher pair", name, batch, compared["decode_wall_ms_per_step"],flush=True)
        del graph, scopes
        gc.collect()
        torch.cuda.empty_cache()
    report["gpu_end"] = gpu_snapshot(device)
    save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6", "cuda:7"))
    for name in ("primary", "plan", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
