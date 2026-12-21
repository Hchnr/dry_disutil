"""Check native OLMo 2 prefill row restoration and full requests on pinned text."""

import argparse
import gc
import json
import os
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from bench_fixed_olmo_prefill import profile_ranges
from bench_olmo2_qk_pair_graph import CHECKPOINT, LENGTH, WORKSPACE, measured_request, proof
from bench_olmo2_qk_pair_teacher import TEACHER, digest
from bench_olmo2_qk_pair_teacher import freeze as freeze_teacher
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_plane_validation import load_checkpoint

from drydistill.compact_pair_prefill import CompactPairPrefill
from drydistill.eval_data import sha256
from drydistill.eval_run import save

PRIOR = Path("reports/query_compact/olmo2_qk_pair_graph")
ARMS = ("teacher_native", "student_native", "student_graph", "student_restore")
ROUNDS, PROFILES = 8, 2
METRICS = ("prefill_wall_ms", "prefill_cuda_ms", "decode_wall_ms_per_step", "decode_cuda_ms_per_step", "request_wall_ms")


def freeze(args):
    original, inputs = freeze_teacher(SimpleNamespace(device=args.device, primary=PRIOR / "h100.json"))
    teacher_plan, teacher_result = (PRIOR / name for name in ("teacher_plan.json", "teacher_h100.json"))
    earlier = json.loads(teacher_result.read_text())
    if (json.loads(teacher_plan.read_text()) != original or earlier["plan_sha256"] != sha256(teacher_plan)
            or "gpu_end" not in earlier or len(earlier["cases"]) != 4):
        raise ValueError("Expected the complete frozen, same-prompt OLMo 2 teacher comparison")
    code = (f"scripts/{Path(__file__).name}", "scripts/bench_fixed_olmo_prefill.py",
            "scripts/bench_olmo2_qk_pair_graph.py", "scripts/bench_olmo2_qk_pair_teacher.py",
            "src/drydistill/compact_projection_prefill.py", "src/drydistill/compact_projection_pair_graph.py",
            "src/drydistill/compact_pair_prefill.py", "src/drydistill/query_compact.py", "scripts/olmo2_plane_validation.py")
    design = {
        "device": args.device, "models": {"teacher": original["teacher_model"], "student": original["checkpoint"]},
        "parameters": {"teacher": original["teacher_parameters"], "student": original["parameters"]},
        "student_weight_sha256": original["weights"]["model.safetensors"]["sha256"],
        "teacher_weight_shards": original["teacher_weight_shards"], "prompts": original["prompts"],
        "batch_sizes": original["batch_sizes"], "forced_decode_steps": original["forced_decode_steps"],
        "teacher_trial_sha256": sha256(teacher_plan), "teacher_trial_results_sha256": sha256(teacher_result),
        "student_trial_sha256": sha256(PRIOR / "plan.json"), "student_trial_results_sha256": sha256(PRIOR / "h100.json"),
        "arms": list(ARMS), "timed_rounds": ROUNDS, "warmup_rounds": 1, "separate_profile_rounds": PROFILES,
        "comparison": "paired bootstrap ratio of arm medians over fully rotated real requests, on the same device",
        "exactness": "all 65 complete vocab vectors and 8 greedy generated IDs match across student arms before timing",
        "dtype": original["dtype"], "attention": original["attention"], "cache": original["cache"],
        "cublas_workspace_config": WORKSPACE, "deterministic_algorithms": True,
        "code_sha256": {path: sha256(path) for path in code},
    }
    return design, inputs


def paired(rows, measures):
    rand = np.random.default_rng(9217)
    bootstrap = rand.integers(len(rows), size=(10000, len(rows)))
    out = {}
    for name in measures:
        values = {arm: np.array([row["measurements"][arm][name] for row in rows]) for arm in ARMS}
        central = {arm: float(np.median(y)) for arm, y in values.items()}
        relative = {}
        for reference in ARMS[:-1]:
            ratios = np.median(values[ARMS[-1]][bootstrap], axis=1) / np.median(values[reference][bootstrap], axis=1)
            relative[reference] = {
                "percent": 100 * (central[ARMS[-1]] / central[reference] - 1),
                "paired_95ci": (100 * (np.quantile(ratios, [0.025, 0.975]) - 1)).tolist(),
            }
        out[name] = {"ms": central, "combined_relative_percent": relative}
    return out


def profile(model, prompt, scope):
    with scope(), profile_ranges(model) as ranges:
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        output = model(prompt, use_cache=True, logits_to_keep=1)
        stop.record()
        stop.synchronize()
        del output
        if len(ranges["qk_gemm"]) != 64 or len(ranges["sdpa"]) != 32:
            raise ValueError("The separate profiler must observe every native Q/K projection and SDPA call")
        values = {key: sum(a.elapsed_time(b) for a, b in spans) for key, spans in ranges.items()}
        values["qk_restore_and_energy"] = values["qk"] - values["qk_gemm"]
        values["total"] = start.elapsed_time(stop)
        return values


@torch.inference_mode()
def run(args):
    design, inputs = freeze(args)
    if args.plan.exists() and json.loads(args.plan.read_text()) != design:
        raise ValueError("The frozen OLMo 2 prefill comparison changed")
    if not args.plan.exists():
        save(args.plan, design)
    if args.freeze_only:
        return
    if args.output.exists() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use a fresh output and the fixed CUDA workspace setting")
    if digest(CHECKPOINT / "model.safetensors") != design["student_weight_sha256"]:
        raise ValueError("The optimized checkpoint must use the original accepted weights")
    for name, shard in design["teacher_weight_shards"].items():
        hash_path = TEACHER / name
        if hash_path.stat().st_size != shard["size"] or digest(hash_path) != shard["oid"]:
            raise ValueError(f"Changed native full teacher shard {name}")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    initial_gpu = gpu_snapshot(device)
    models, resident = {}, {}
    for name, path in (("teacher", TEACHER), ("student", CHECKPOINT)):
        before = torch.cuda.memory_allocated(device)
        models[name] = load_checkpoint(path, device)
        torch.cuda.synchronize(device)
        resident[name] = torch.cuda.memory_allocated(device) - before
        if sum(value.numel() for value in models[name].parameters()) != design["parameters"][name]:
            raise ValueError(f"Unexpected native physical parameter count for {name}")
    result = {"freeze_sha256": sha256(args.plan), "gpu_start": initial_gpu, "resident_model_bytes": resident,
              "cases": [], "setup": []}
    for batch in design["batch_sizes"]:
        used = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        runtime = CompactPairPrefill(models["student"], batch)
        torch.cuda.synchronize(device)
        result["setup"].append({"batch": batch, "wall_ms": 1000 * (time.perf_counter() - start),
                                "incremental_bytes": torch.cuda.memory_allocated(device) - used})
        scopes = {"teacher_native": nullcontext, "student_native": nullcontext,
                  "student_graph": partial(runtime.active, restore=False), "student_restore": runtime.active}
        for cohort in design["prompts"]:
            prompt, suffix = torch.tensor(inputs[cohort][:batch], device=device).split((LENGTH[cohort], design["forced_decode_steps"]), dim=1)
            aliases = dict(zip(("native", "separate_graphs", "paired_graph"), ARMS[1:], strict=True))
            checked = proof(models["student"], prompt, suffix, {key: scopes[role] for key, role in aliases.items()})
            case = {"cohort": cohort, "batch": batch, "prompt_tokens": LENGTH[cohort],
                    "student_exactness": {aliases[alias]: value for alias, value in checked.items()}}
            result["cases"].append(case)
            save(args.output, result)
            if not all(entry["full_logits_bitwise_equal"] and entry["greedy_exact"] for entry in checked.values()):
                raise ValueError("The student prefill restoration changed frozen logits or native greedy IDs")
            print("Prefill restore exact", cohort, batch, flush=True)
            profiles = []
            for rep in range(PROFILES):
                order = ARMS if rep % 2 == 0 else ARMS[::-1]
                profiles.append({"order": order, "components": {
                    arm: profile(models[arm.split("_")[0]], prompt, scopes[arm]) for arm in order}})
            case["separate_prefill_profile"] = profiles
            save(args.output, result)
            observations = []
            for rep in range(ROUNDS + 1):
                offset = (batch + rep) % len(ARMS)
                order = ARMS[offset:] + ARMS[:offset]
                timings = {}
                for arm in order:
                    reps = runtime.decode.replays
                    timings[arm] = measured_request(models[arm.split("_")[0]], prompt, suffix, scopes[arm], device)
                    expected = 32 * design["forced_decode_steps"] if arm in ARMS[2:] else 0
                    count = runtime.decode.replays - reps
                    if count != expected:
                        raise ValueError(f"Unexpected number of native compact Q/K graph launches for {arm}: {count}")
                    timings[arm]["paired_graph_replays"] = count
                if rep:
                    observations.append({"order": order, "measurements": timings})
            case.update(rounds=observations, paired=paired(observations, METRICS), gpu_after=gpu_snapshot(device))
            save(args.output, result)
            print("Prefill restore timed", cohort, batch, case["paired"]["prefill_wall_ms"],
                  case["paired"]["request_wall_ms"], flush=True)
        del runtime, scopes
        gc.collect()
        torch.cuda.empty_cache()
    result["gpu_end"] = gpu_snapshot(device)
    save(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
