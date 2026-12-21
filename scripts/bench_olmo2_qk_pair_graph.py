"""Compare native, separate-graph, and paired-graph BF16 OLMo 2 decoding."""

import argparse
import gc
import hashlib
import json
import os
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_plane_validation import load_checkpoint
from tokenizers import Tokenizer

from drydistill.compact_projection_pair_graph import CompactQKPairGraphs
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save

CHECKPOINT = Path("/tmp/dry_disutil_20261218/olmo2_7b/ffn_diagonal_propagation_4pct")
QUALITY = Path("reports/query_compact/olmo2_diagonal_general_quality/protocol.json")
ALIAS = "ffn_diagonal_propagation_4pct"
PARAMETERS = 7_004_286_976
SOURCE = {"c4": Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"),
          "pg19": Path("data/pg19_long/wiki_pg19_validation.jsonl")}
LENGTH = {"c4": 1024, "pg19": 3968}
NAMESPACE = "drydistill/olmo2-qk-pair-graph/v1/"
ARMS = ("native", "separate_graphs", "paired_graph")
DECODE, WARMUP, ROUNDS = 64, 1, 9
MICRO_LAYERS, MICRO_STEPS, MICRO_ROUNDS = (1, 16, 32), 64, 15
WORKSPACE = ":4096:8"


def freeze(args):
    quality = json.loads(QUALITY.read_text())
    official = quality["frozen_files"][ALIAS]
    if Path(quality["model_paths"][ALIAS]) != CHECKPOINT or quality["parameters"][ALIAS] != PARAMETERS:
        raise ValueError("Expected the original independently accepted OLMo 2 physical model")
    for name, expected in official.items():
        if name != "model.safetensors" and sha256(CHECKPOINT / name) != expected["sha256"]:
            raise ValueError(f"Changed fixed OLMo 2 metadata: {name}")
    cfg = json.loads((CHECKPOINT / "config.json").read_text())
    if max(LENGTH.values()) + DECODE > cfg["max_position_embeddings"] or cfg["model_type"] != "olmo2":
        raise ValueError("All timings must stay within the original model context")
    tokenizer = Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json"))
    docs = {}
    tokens = {}
    for name, path in SOURCE.items():
        ordered = sorted(read_jsonl(path), key=lambda row: hashlib.sha256(
            (NAMESPACE + name + "/" + row["id"]).encode()).digest())
        ids, selections = [], []
        for row in ordered:
            encoded = tokenizer.encode(row["text"], add_special_tokens=False).ids
            length = LENGTH[name] + DECODE
            if len(encoded) >= length:
                prefix = encoded[:length]
                selections.append({"id": row["id"], "token_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest()})
                ids.append(prefix)
            if len(ids) == 2:
                break
        if len(ids) != 2:
            raise ValueError(f"Insufficient real input text for both frozen {name} prompts")
        docs[name] = {"path": str(path), "sha256": sha256(path), "content": selections, "prompt_tokens": LENGTH[name]}
        tokens[name] = ids
    code = (f"scripts/{Path(__file__).name}", "src/drydistill/compact_projection_pair_graph.py",
            "src/drydistill/query_compact.py", "scripts/olmo2_plane_validation.py")
    plan = {"checkpoint": str(CHECKPOINT), "parameters": PARAMETERS, "weights": official, "quality_protocol_sha256": sha256(QUALITY),
            "device": args.device, "dtype": "bfloat16", "attention": "native OLMo 2 RoPE and SDPA", "cache": "native dynamic KV cache",
            "prompt_namespace": NAMESPACE, "prompts": docs, "batch_sizes": [1, 2], "forced_decode_steps": DECODE,
            "greedy_audit_steps": 8, "arms": list(ARMS), "timed_rounds": ROUNDS, "warmup_rounds": WARMUP,
            "micro_layers": list(MICRO_LAYERS), "micro_calls": MICRO_STEPS, "micro_rounds": MICRO_ROUNDS,
            "comparison": "paired bootstrap ratio of medians over interleaved whole requests or isolated projection loops",
            "exactness": "all full-vocabulary requested logits and eight native greedy token IDs agree exactly before timing",
            "cublas_workspace_config": WORKSPACE, "deterministic": True,
            "code_sha256": {name: sha256(name) for name in code}}
    return plan, tokens


def proof(model, prompt, suffix, scopes):
    ref = None
    ref_tokens = None
    proof = {}
    for arm in ARMS:
        with scopes[arm]():
            output = model(prompt, use_cache=True, logits_to_keep=1)
            logits = [output.logits.cpu()]
            for token in suffix.split(1, dim=1):
                output = model(token, use_cache=True, past_key_values=output.past_key_values, logits_to_keep=1)
                logits.append(output.logits.cpu())
            del output
            ids = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                                 max_new_tokens=8, min_new_tokens=8, pad_token_id=model.config.eos_token_id)
        observed = torch.stack(logits)
        generated = ids[:, prompt.shape[1]:].tolist()
        if ref is None:
            ref, ref_tokens = observed, generated
        delta = float((observed.float() - ref.float()).abs().max())
        proof[arm] = {"full_logits_bitwise_equal": observed.equal(ref), "maximum_logit_absolute_difference": delta,
                      "greedy_exact": generated == ref_tokens, "greedy_ids": generated}
    return proof


def measured_request(model, prompt, suffix, scope, device):
    with scope():
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start, filled, stop = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        wall = time.perf_counter()
        output = model(prompt, use_cache=True, logits_to_keep=1)
        filled.record()
        filled.synchronize()
        prefill_wall = time.perf_counter() - wall
        for token in suffix.split(1, dim=1):
            output = model(token, use_cache=True, past_key_values=output.past_key_values, logits_to_keep=1)
        stop.record()
        stop.synchronize()
        complete = time.perf_counter() - wall
        return {"prefill_wall_ms": 1000 * prefill_wall, "prefill_cuda_ms": start.elapsed_time(filled),
                "decode_wall_ms_per_step": 1000 * (complete - prefill_wall) / DECODE,
                "decode_cuda_ms_per_step": filled.elapsed_time(stop) / DECODE,
                "request_wall_ms": 1000 * complete, "allocated_peak_delta": torch.cuda.max_memory_allocated(device) - before}


def paired(rows, fields):
    rng = np.random.default_rng(27_326)
    sampled = rng.integers(0, len(rows), size=(10000, len(rows)))
    medians, effects = {}, {}
    for key in fields:
        values = {arm: np.array([row["measurements"][arm][key] for row in rows]) for arm in ARMS}
        medians[key] = {arm: float(np.median(v)) for arm, v in values.items()}
        effects[key] = {}
        target = values["paired_graph"]
        for ref in ARMS[:-1]:
            delta = 100 * (np.median(target[sampled], axis=1) / np.median(values[ref][sampled], axis=1) - 1)
            effects[key][ref] = {"percent": 100 * (medians[key]["paired_graph"] / medians[key][ref] - 1),
                                 "paired_95ci": np.quantile(delta, [0.025, 0.975]).tolist()}
    return medians, effects


def micro(model, batch, scopes, device):
    rng = torch.Generator(device=device).manual_seed(933)
    outputs = []
    for layer in MICRO_LAYERS:
        attn = model.model.layers[layer - 1].self_attn
        width = attn.q_proj.weight.shape[1]
        hidden = torch.randn((batch, 1, width), generator=rng, device=device, dtype=torch.bfloat16)
        results = []
        for index in range(MICRO_ROUNDS + WARMUP):
            offset = (index + layer) % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            current = {}
            for arm in order:
                with scopes[arm]():
                    torch.cuda.synchronize(device)
                    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    now = time.perf_counter()
                    for _ in range(MICRO_STEPS):
                        q = attn.q_proj(hidden)
                        k = attn.k_proj(hidden)
                    stop.record()
                    stop.synchronize()
                    current[arm] = {"cuda_us": start.elapsed_time(stop) * 1000 / MICRO_STEPS,
                                    "wall_us": (time.perf_counter() - now) * 1e6 / MICRO_STEPS}
                    if index == 0 and arm == order[0]:
                        expected = (q.clone(), k.clone())
                    if index == 0 and (not q.equal(expected[0]) or not k.equal(expected[1])):
                        raise ValueError(f"A captured projection changed layer {layer} output")
            if index >= WARMUP:
                results.append({"order": list(order), "measurements": current})
        medians, effects = paired(results, ("cuda_us", "wall_us"))
        outputs.append({"layer": layer, "batch": batch, "rows": results, "medians": medians, "relative_percent": effects})
    return outputs


@torch.inference_mode()
def run(args):
    plan, inputs = freeze(args)
    if args.freeze.exists() and json.loads(args.freeze.read_text()) != plan:
        raise ValueError("The existing timing plan changed")
    if not args.freeze.exists():
        save(args.freeze, plan)
    if args.freeze_only:
        return
    if args.output.exists() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use a new output path and freeze the deterministic CUDA workspace before the run")
    with (CHECKPOINT / "model.safetensors").open("rb") as file:
        weight_hash = hashlib.file_digest(file, "sha256").hexdigest()
    if weight_hash != plan["weights"]["model.safetensors"]["sha256"]:
        raise ValueError("The exact quality-accepted checkpoint weights changed")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    initial = gpu_snapshot(device)
    model = load_checkpoint(CHECKPOINT, device)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("The loaded original OLMo 2 parameter count changed")
    torch.cuda.synchronize(device)
    result = {"freeze_sha256": sha256(args.freeze), "device": args.device, "gpu_start": initial,
              "resident_model_bytes": torch.cuda.memory_allocated(device), "cases": [], "micro": [], "setup": []}
    for batch in plan["batch_sizes"]:
        start = torch.cuda.memory_allocated(device)
        separate = CompactQKPairGraphs(model, batch, shared=False)
        torch.cuda.synchronize(device)
        single_added = torch.cuda.memory_allocated(device) - start
        shared = CompactQKPairGraphs(model, batch)
        torch.cuda.synchronize(device)
        pair_added = torch.cuda.memory_allocated(device) - start - single_added
        result["setup"].append({"batch": batch, "separate_graph_added_bytes": single_added, "paired_graph_added_bytes": pair_added})
        scopes = {"native": nullcontext, "separate_graphs": separate.active, "paired_graph": shared.active}
        result["micro"].extend(micro(model, batch, scopes, device))
        save(args.output, result)
        print("QK micrographs completed", batch, flush=True)
        for cohort, frozen in plan["prompts"].items():
            prompt, suffix = torch.tensor(inputs[cohort][:batch], device=device).split((LENGTH[cohort], DECODE), dim=1)
            case = {"batch": batch, "cohort": cohort, "prompt_tokens": LENGTH[cohort], "proof": proof(model, prompt, suffix, scopes)}
            result["cases"].append(case)
            save(args.output, result)
            if not all(p["full_logits_bitwise_equal"] and p["greedy_exact"] for p in case["proof"].values()):
                raise ValueError(f"The exactness gate failed for {cohort} batch {batch}")
            measurements = []
            for index in range(ROUNDS + WARMUP):
                offset = (index + batch) % len(ARMS)
                order = ARMS[offset:] + ARMS[:offset]
                timings, replays = {}, {}
                for arm in order:
                    runtime = {"separate_graphs": separate, "paired_graph": shared}.get(arm)
                    before = runtime.replays if runtime else 0
                    timings[arm] = measured_request(model, prompt, suffix, scopes[arm], device)
                    replays[arm] = runtime.replays - before if runtime else 0
                if replays != {"native": 0, "separate_graphs": DECODE * 64, "paired_graph": DECODE * 32}:
                    raise ValueError(f"Unexpected native step replay coverage: {replays}")
                if index >= WARMUP:
                    measurements.append({"order": list(order), "measurements": timings, "replays": replays})
            fields = ("prefill_wall_ms", "decode_wall_ms_per_step", "decode_cuda_ms_per_step", "request_wall_ms")
            medians, effects = paired(measurements, fields)
            case.update(rows=measurements, medians=medians, relative_percent=effects, gpu_after=gpu_snapshot(device))
            save(args.output, result)
            print("QK pair native", cohort, batch, medians["decode_wall_ms_per_step"],
                  effects["decode_wall_ms_per_step"], flush=True)
        del scopes, shared, separate, runtime
        gc.collect()
        torch.cuda.empty_cache()
    result["gpu_end"] = gpu_snapshot(device)
    save(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6", "cuda:7"))
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
