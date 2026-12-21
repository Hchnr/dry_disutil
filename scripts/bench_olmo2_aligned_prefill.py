"""Measure real request speed and token parity of the numerically distinct aligned GEMM."""

import argparse
import gc
import hashlib
import json
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from bench_olmo2_prefill_restore import freeze as prefill_freeze
from bench_olmo2_qk_pair_graph import CHECKPOINT, DECODE, LENGTH, PARAMETERS, WORKSPACE, measured_request
from bench_olmo2_qk_pair_teacher import TEACHER, digest
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_plane_validation import load_checkpoint
from tokenizers import Tokenizer

from drydistill.compact_aligned_prefill import AlignedCompactPairPrefill, AlignedQKWeights
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save


PREVIOUS = Path("reports/query_compact/olmo2_prefill_restore")
SOURCE = {"c4": Path("data/olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl"),
          "pg19": Path("data/pg19_long/wiki_pg19_test.jsonl")}
NAMESPACE = "drydistill/olmo2-aligned-prefill-new-requests/v1/"
ARMS = ("teacher_native", "student_triton", "student_aligned")
ROUNDS, GROUPS, ALIGNMENT = 6, 2, 128
METRICS = ("prefill_wall_ms", "prefill_cuda_ms", "decode_wall_ms_per_step", "request_wall_ms")


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def freeze(args):
    previous, _ = prefill_freeze(SimpleNamespace(device=args.device))
    profile_path, diagnostic_path = (PREVIOUS / name for name in ("h100.json", "alignment.json"))
    timing, alignment = (json.loads(path.read_text()) for path in (profile_path, diagnostic_path))
    micro_plan = PREVIOUS / "alignment_plan.json"
    if (timing["freeze_sha256"] != sha256(PREVIOUS / "plan.json") or "gpu_end" not in timing
            or alignment["plan_sha256"] != sha256(micro_plan) or alignment["eligible_for_exact_runtime"]
            or any(case["paired"]["paired_95ci"][-1] >= -5 for case in alignment["cases"])):
        raise ValueError("Expected the prior finished exact restoration and independent faster, non-bitwise GEMM")
    tokenizer = Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json"))
    disallowed = {name: {row["id"] for row in case["content"]} for name, case in previous["prompts"].items()}
    old_tokens = {row["token_sha256"] for case in previous["prompts"].values() for row in case["content"]}
    documents, token_ids = {}, {}
    for name, source in SOURCE.items():
        items = (row for row in read_jsonl(source) if row["id"] not in disallowed[name])
        rank = sorted(items, key=lambda row: hashlib.sha256((NAMESPACE + name + "/" + row["id"]).encode()).digest())
        selected, ids, seen = [], [], set(old_tokens)
        for row in rank:
            text = tokenizer.encode(row["text"], add_special_tokens=False).ids
            stop = LENGTH[name] + DECODE
            if len(text) >= stop and token_hash(text[:stop]) not in seen:
                original = text[:stop]
                fingerprint = token_hash(original)
                selected.append({"id": row["id"], "input_token_sha256": fingerprint})
                ids.append(original)
                seen.add(fingerprint)
            if len(ids) == GROUPS * 2:
                break
        if len(ids) != GROUPS * 2:
            raise ValueError(f"Expected four independently chosen {name} documents")
        documents[name] = {"path": str(source), "sha256": sha256(source), "docs": selected, "prefix_tokens": LENGTH[name]}
        token_ids[name] = ids
    code = (f"scripts/{Path(__file__).name}", "scripts/bench_olmo2_prefill_restore.py", "scripts/bench_olmo2_qk_pair_graph.py",
            "scripts/bench_olmo2_qk_pair_teacher.py", "src/drydistill/compact_aligned_prefill.py",
            "src/drydistill/compact_pair_prefill.py", "src/drydistill/compact_projection_prefill.py",
            "src/drydistill/compact_projection_pair_graph.py", "src/drydistill/query_compact.py")
    design = {**previous, "arms": list(ARMS), "prompts": documents, "source_namespace": NAMESPACE,
              "excluded_prior_document_ids": {k: sorted(v) for k, v in disallowed.items()},
              "source_profile_sha256": sha256(profile_path), "failed_bitwise_diagnostic_sha256": sha256(diagnostic_path),
              "failed_bitwise_plan_sha256": sha256(micro_plan), "alignment": ALIGNMENT,
              "numerical_dtype": "same BF16 weight and hidden storage and same torch F.linear/cuBLAS accumulation interface",
              "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
              "precision_groups": GROUPS, "timing_uses_group": 0, "precision_steps": DECODE,
              "exactness": "record all forced full-vocabulary differences and every 64-step free-greedy ID, no assumption of exactness",
              "greedy": "independent greedy rollouts from each prefix, no forced IDs and no early EOS stop",
              "timed_rounds": ROUNDS, "warmup_rounds": 1, "code_sha256": {name: sha256(name) for name in code}}
    del design["separate_profile_rounds"]
    return design, token_ids


def forced(model, prefix, suffix, scope):
    with scope():
        output = model(prefix, use_cache=True, logits_to_keep=1)
        all_logits = [output.logits[:, -1].clone()]
        for token in suffix.split(1, dim=1):
            output = model(token, past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
            all_logits.append(output.logits[:, -1].clone())
    return torch.stack(all_logits)


def greedy(model, prefix, scope):
    with scope():
        output = model(prefix, use_cache=True, logits_to_keep=1)
        tokens = []
        for step in range(DECODE):
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens.append(token)
            if step + 1 < DECODE:
                output = model(token, past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
    return torch.cat(tokens, dim=-1).tolist()


def differences(baseline, optimized, first):
    out = []
    for a, b in zip(baseline, optimized, strict=True):
        departed = [i for i, (u, v) in enumerate(zip(a, b, strict=True), first) if u != v]
        out.append({"baseline_ids": a, "aligned_ids": b, "mismatches": len(departed),
                    "first_mismatch": departed[0] if departed else None})
    return out


def compare_precision(model, prefix, suffix, before, after):
    baseline, optimized = forced(model, prefix, suffix, before), forced(model, prefix, suffix, after)
    exact = baseline.equal(optimized)
    selected_before = baseline.argmax(dim=-1).T.tolist()
    selected_after = optimized.argmax(dim=-1).T.tolist()
    base = baseline.float()
    residual = optimized.float() - base
    base_per_step = base.norm(dim=-1).clamp_min(1e-30)
    per_step = (residual.norm(dim=-1) / base_per_step).T.tolist()
    max_per_step = residual.abs().amax(dim=-1).T.tolist()
    ratio = float(residual.norm() / base.norm().clamp_min(1e-30))
    maximum = float(residual.abs().max())
    del baseline, optimized, base, residual
    free = differences(greedy(model, prefix, before), greedy(model, prefix, after), 1)
    return {"bitwise": exact, "whole_forced_relative_l2": ratio, "maximum_forced_absolute_difference": maximum,
            "relative_l2_by_step_per_document": per_step, "maximum_absolute_difference_by_step_per_document": max_per_step,
            "forced_argmax_comparison": differences(selected_before, selected_after, 0), "greedy_comparison": free}


def paired(observations):
    rng = np.random.default_rng(892_128)
    choices = rng.integers(len(observations), size=(10000, len(observations)))
    out = {}
    for field in METRICS:
        values = {arm: np.array([row["measurements"][arm][field] for row in observations]) for arm in ARMS}
        central = {arm: float(np.median(values[arm])) for arm in ARMS}
        effects = {}
        target = values[ARMS[-1]]
        for ref in ARMS[:-1]:
            ratio = np.median(target[choices], axis=1) / np.median(values[ref][choices], axis=1)
            effects[ref] = {"percent": 100 * (central[ARMS[-1]] / central[ref] - 1),
                            "paired_95ci": (100 * (np.quantile(ratio, [0.025, 0.975]) - 1)).tolist()}
        out[field] = {"median_ms": central, "relative_percent": effects}
    return out


@torch.inference_mode()
def run(args):
    design, tokens = freeze(args)
    if args.plan.exists() and json.loads(args.plan.read_text()) != design:
        raise ValueError("The independently locked alignment experiment changed")
    if not args.plan.exists():
        save(args.plan, design)
    if args.freeze_only:
        return
    if args.output.exists() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use a fresh destination and the frozen deterministic CUDA workspace")
    if digest(CHECKPOINT / "model.safetensors") != design["student_weight_sha256"]:
        raise ValueError("The student BF16 weight source changed")
    for name, entry in design["teacher_weight_shards"].items():
        if digest(TEACHER / name) != entry["oid"]:
            raise ValueError(f"Changed official teacher shard: {name}")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    result = {"freeze_sha256": sha256(args.plan), "gpu_start": gpu_snapshot(device), "cases": []}
    models = {}
    for key, path in (("teacher", TEACHER), ("student", CHECKPOINT)):
        models[key] = load_checkpoint(path, device)
        models[key].requires_grad_(False)
        if sum(p.numel() for p in models[key].parameters()) != design["parameters"][key]:
            raise ValueError(f"Unexpected native {key} physical parameter count")
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    aligned = AlignedQKWeights(models["student"], alignment=ALIGNMENT)
    torch.cuda.synchronize(device)
    if sum(p.numel() for p in models["student"].parameters()) != PARAMETERS:
        raise ValueError("Alignment must preserve the logical parameter shapes")
    result.update(packed_padding_bytes=aligned.padding_bytes, allocated_padding_bytes=torch.cuda.memory_allocated(device)-before)
    for batch in design["batch_sizes"]:
        runtime = AlignedCompactPairPrefill(models["student"], batch, aligned)
        scopes = {"teacher_native": nullcontext, "student_triton": runtime.active,
                  "student_aligned": partial(runtime.active, aligned=True)}
        for cohort in design["prompts"]:
            case = {"cohort": cohort, "batch": batch, "prefix_tokens": LENGTH[cohort], "precision": []}
            result["cases"].append(case)
            for group in range(GROUPS):
                start = group * 2
                text = torch.tensor(tokens[cohort][start:start+batch], device=device)
                prefix, suffix = text.split((LENGTH[cohort], DECODE), dim=1)
                checked = compare_precision(models["student"], prefix, suffix, scopes["student_triton"], scopes["student_aligned"])
                checked.update(group=group, documents=[d["id"] for d in design["prompts"][cohort]["docs"][start:start+batch]])
                case["precision"].append(checked)
                save(args.output, result)
                print("Aligned precision", cohort, batch, group, checked["bitwise"],
                      checked["whole_forced_relative_l2"], checked["maximum_forced_absolute_difference"],
                      [(u["mismatches"], u["first_mismatch"]) for u in checked["greedy_comparison"]], flush=True)
            text = torch.tensor(tokens[cohort][:batch], device=device)
            prefix, suffix = text.split((LENGTH[cohort], DECODE), dim=1)
            observations = []
            for rep in range(ROUNDS + 1):
                index = (rep + batch) % len(ARMS)
                order = ARMS[index:] + ARMS[:index]
                timings = {}
                for arm in order:
                    before_replays = runtime.runtime.decode.replays
                    timings[arm] = measured_request(models[arm.split("_")[0]], prefix, suffix, scopes[arm], device)
                    count = runtime.runtime.decode.replays - before_replays
                    if count != (DECODE * 32 if arm != "teacher_native" else 0):
                        raise ValueError("A full measured request used a different native decode route")
                    timings[arm]["decode_replays"] = count
                if rep:
                    observations.append({"order": order, "measurements": timings})
            case.update(rounds=observations, paired=paired(observations), gpu_after=gpu_snapshot(device))
            save(args.output, result)
            print("Aligned timing", cohort, batch, case["paired"]["prefill_wall_ms"],
                  case["paired"]["request_wall_ms"], flush=True)
        del scopes, runtime
        gc.collect()
        torch.cuda.empty_cache()
    result["all_tested_greedy_ids_equal"] = all(not row["mismatches"] for item in result["cases"]
                                               for p in item["precision"] for row in p["greedy_comparison"])
    result["all_tested_forced_logits_bitwise_equal"] = all(p["bitwise"] for c in result["cases"] for p in c["precision"])
    result["gpu_end"] = gpu_snapshot(device)
    save(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
