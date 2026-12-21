"""Pair native Qwen FFN requests on frozen real prompts and teacher continuations."""

import argparse
import os
import statistics
import time
from hashlib import sha256 as digest
from pathlib import Path

import numpy as np
import torch
import transformers
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from score_qwen15b_tied_tail import hash_weight, read
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save

STUDY = Path("reports/query_compact/qwen15b_ffn_ridge_fold")
QUALITY = STUDY / "general_quality"
REPORT = STUDY / "native_runtime"
EARLIER = Path("reports/query_compact/qwen15b_full_vocab_dedup/native_runtime/protocol.json")
ARMS = ("teacher", "uniform")
WORKSPACE = ":4096:8"
LIMITS, BATCHES, DECODE, WARMUP, REPEATS = (512, 2048), (1, 2), 32, 2, 9
METRICS = ("first_token_wall_ms", "decode_wall_ms_per_step", "request_wall_ms", "first_token_cuda_ms",
           "decode_cuda_ms_per_step", "request_cuda_ms", "peak_extra_bytes")


def token_digest(tokens):
    return digest(np.asarray(tokens, dtype="<i8").tobytes()).hexdigest()


def freeze(args):
    private_plan, construction = (STUDY / name for name in ("plan.json", "construction.json"))
    quality_plan, decision = (QUALITY / name for name in ("protocol.json", "quality_gate_decisions.json"))
    stricter = STUDY / "development/decision.json"
    profile, quality, decision_read, cases_ref, old, built = map(read, (private_plan, quality_plan, decision, EARLIER, stricter, construction))
    if (built["plan_sha256"] != sha256(private_plan) or decision_read["uniform"]["qualification"] != "pass"
            or decision_read["uniform"]["parameters"] != profile["parameters"] or "uniform" in old["passed"]
            or built["arms"]["uniform"]["model.safetensors"] != quality["frozen_files"]["uniform"]["model.safetensors"]["sha256"]):
        raise ValueError("Expected the original uniform FFN that passed the main gate and stopped at the stronger PG/C4 gate")
    tokenizer = Tokenizer.from_file(str(Path(profile["source"]) / "tokenizer.json"))
    prompts, registered = {}, {}
    for cohort, task in (("pg19", "wiki_pg19_validation"), ("c4", "wiki_c4_validation")):
        data = profile["development"][task]
        corpus = Path(data["data"]) / f"{task}.jsonl"
        if sha256(corpus) != data["corpus_sha256"]:
            raise ValueError(f"Changed original corpus for timing: {cohort}")
        exclude = cases_ref["data"][cohort]["ids"]
        items = sorted(read_jsonl(corpus), key=lambda row: digest(f"qwen15b-ffn-native/{cohort}/{row['id']}".encode()).digest())
        kept = []
        for row in items:
            if row["id"] in exclude or len(row["text"]) < max(LIMITS):
                continue
            tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
            if len(tokens) >= max(LIMITS):
                kept.append((row["id"], tokens))
            if len(kept) == max(BATCHES):
                break
        if len(kept) < max(BATCHES):
            raise ValueError(f"Not enough disjoint real text for {cohort}")
        prompts[cohort] = [tokens for _, tokens in kept]
        registered[cohort] = {"corpus": str(corpus), "corpus_sha256": data["corpus_sha256"],
                              "previous_benchmark_ids_excluded": exclude, "new_ids": [identifier for identifier, _ in kept],
                              "prefix_token_sha256": {str(n): [token_digest(tokens[:n - 1]) for _, tokens in kept] for n in LIMITS}}
    code = (Path(__file__), Path("scripts/compression_nll.py"), Path("scripts/bench_olmo_bpe_native.py"),
            Path("scripts/score_qwen15b_tied_tail.py"), Path("src/drydistill/eval_data.py"), Path("src/drydistill/eval_run.py"))
    return {"device": args.device, "model_paths": quality["model_paths"], "frozen_files": quality["frozen_files"],
            "parameters": quality["parameters"], "documents": registered,
            "registered_quality": {str(path): sha256(path) for path in (private_plan, construction, quality_plan, decision,
                                                                       stricter, QUALITY / "quality_gate.csv", EARLIER)},
            "code_sha256": {str(path): sha256(path) for path in code}, "cublas_workspace_config": WORKSPACE,
            "torch_deterministic": True, "dtype": "bfloat16", "attention": "native Qwen SDPA/RoPE",
            "contexts": list(LIMITS), "batches": list(BATCHES), "generated_tokens": DECODE,
            "warmup_pairs": WARMUP, "measured_pairs": REPEATS, "pairs_order": "alternate AB/BA, counterbalance case parity",
            "prompt": "native EOS plus original document token prefix",
            "free_generation": "native HF generate, min=max=32; one exact token sequence per arm and case",
            "timed_request": "same native BF16 cached forward and argmax; feed identical 31 fixed words from the verified original teacher 32-step greedy continuation",
            "timing_boundary": "request from ready common token input to return of 32 decoded token IDs; no text re-encoding",
            "bootstrap": {"replicates": 10000, "seed": 20261219}}, prompts


def match(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError("Differing number of native generation sequences")
    results = []
    for first, second in zip(reference, candidate, strict=True):
        differences = [i for i, (a, b) in enumerate(zip(first, second, strict=True)) if a != b]
        results.append({"tokens": len(first), "equal_positions": len(first) - len(differences),
                        "first_different_generated_index": differences[0] if differences else None,
                        "complete_match": not differences})
    return results


def timed_request(model, prefix, suffix, masks, eos, device):
    start, first, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    resident = torch.cuda.memory_allocated(device)
    wall_start = time.perf_counter()
    start.record()
    prefill = model(input_ids=prefix, attention_mask=masks[0], logits_to_keep=1, use_cache=True)
    token_logits = prefill.logits[:, -1].float()
    token_logits[:, eos] = -torch.inf
    token = token_logits.argmax(dim=-1)
    first.record()
    first_ids = token.tolist()
    first_time = time.perf_counter()
    cache = prefill.past_key_values
    predictions = []
    for index, ids in enumerate(suffix, 1):
        output = model(input_ids=ids, attention_mask=masks[index], past_key_values=cache,
                       logits_to_keep=1, use_cache=True)
        cache = output.past_key_values
        step_logits = output.logits[:, -1].float()
        step_logits[:, eos] = -torch.inf
        predictions.append(step_logits.argmax(dim=-1))
    generated = torch.stack(predictions, dim=1)
    end.record()
    tail = generated.tolist()
    completed = time.perf_counter()
    return {"first_token_wall_ms": 1000 * (first_time - wall_start),
            "decode_wall_ms_per_step": 1000 * (completed - first_time) / len(suffix),
            "request_wall_ms": 1000 * (completed - wall_start), "first_token_cuda_ms": start.elapsed_time(first),
            "decode_cuda_ms_per_step": first.elapsed_time(end) / len(suffix), "request_cuda_ms": start.elapsed_time(end),
            "peak_extra_bytes": torch.cuda.max_memory_allocated(device) - resident,
            "next_ids_on_fixed_teacher_prefix": [[head, *others] for head, others in zip(first_ids, tail, strict=True)]}


def paired(samples, bootstrap, batch):
    rng = np.random.default_rng(bootstrap["seed"])
    indices = rng.integers(0, len(samples), (bootstrap["replicates"], len(samples)))
    results = {}
    for metric in METRICS:
        a, b = (np.asarray([sample[arm][metric] for sample in samples]) for arm in ARMS)
        regular = 100 * (b / a - 1)
        result = {"median": {"teacher": float(np.median(a)), "uniform": float(np.median(b))},
                  "paired_median_relative_percent": float(np.median(regular)),
                  "paired_ci95": np.quantile(np.median(regular[indices], axis=1), [0.025, 0.975]).tolist()}
        if metric == "decode_wall_ms_per_step":
            rates = 100 * (a / b - 1)
            result["decode_aggregate_tokens_per_second"] = {"teacher": float(1000 * batch / np.median(a)),
                                                             "uniform": float(1000 * batch / np.median(b))}
            result["throughput_relative_percent"] = float(np.median(rates))
            result["throughput_paired_ci95"] = np.quantile(np.median(rates[indices], axis=1), [0.025, 0.975]).tolist()
        results[metric] = result
    return results


@torch.inference_mode()
def run(args, protocol, prompts):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    free, total = torch.cuda.mem_get_info(device)
    needed = 2 * sum(protocol["parameters"].values()) + (3 << 30)
    if free < needed:
        raise ValueError(f"Two checkpoint residents require at least {needed} bytes, available {free}")
    model, memory = {}, {}
    for arm in ARMS:
        source = Path(protocol["model_paths"][arm])
        if any(hash_weight(source / name) != value["sha256"] for name, value in protocol["frozen_files"][arm].items()):
            raise ValueError(f"Frozen native weights changed for {arm}")
        before = torch.cuda.memory_allocated(device)
        model[arm] = load_checkpoint(source, device)
        torch.cuda.synchronize(device)
        memory[arm] = torch.cuda.memory_allocated(device) - before
        widths = {layer.mlp.down_proj.in_features for layer in model[arm].model.layers}
        if (model[arm].dtype != torch.bfloat16 or model[arm].config._attn_implementation != "sdpa"
                or sum(p.numel() for p in model[arm].parameters()) != protocol["parameters"][arm]
                or widths != {8960 if arm == "teacher" else 8832}):
            raise ValueError(f"Unexpected native FFN execution for {arm}")
    eos = model["teacher"].config.eos_token_id
    generation = GenerationConfig(max_new_tokens=DECODE, min_new_tokens=DECODE, do_sample=False, use_cache=True,
                                  pad_token_id=eos, eos_token_id=eos, cache_implementation="dynamic")
    result = {"protocol_sha256": sha256(args.report / "protocol.json"), "torch": torch.__version__,
              "transformers": transformers.__version__, "gpu_start": gpu_snapshot(device), "total_gpu_bytes": total,
              "available_before_model_load_bytes": free, "resident_allocated_bytes": memory, "cases": []}
    for domain, rows in prompts.items():
        for context in LIMITS:
            for batch in BATCHES:
                prefix = torch.tensor([[eos, *tokens[:context - 1]] for tokens in rows[:batch]], device=device)
                masks = [torch.ones((batch, context + offset), dtype=torch.long, device=device) for offset in range(DECODE)]
                greed = {arm: model[arm].generate(input_ids=prefix, attention_mask=masks[0],
                                                generation_config=generation)[:, context:].tolist() for arm in ARMS}
                if any(len(sequence) != DECODE for batch_rows in greed.values() for sequence in batch_rows):
                    raise ValueError("Unexpected native generation length")
                target = torch.tensor(greed["teacher"], device=device)
                fixed = [target[:, i:i + 1].contiguous() for i in range(DECODE - 1)]
                series = []
                for rep in range(WARMUP + REPEATS):
                    order = ARMS if (rep + len(result["cases"])) % 2 == 0 else ARMS[::-1]
                    observations = {arm: timed_request(model[arm], prefix, fixed, masks, eos, device) for arm in order}
                    if rep >= WARMUP:
                        series.append({"order": order, **observations})
                fixed_matches = {arm: [match(greed["teacher"], sample[arm]["next_ids_on_fixed_teacher_prefix"]) for sample in series]
                                 for arm in ARMS}
                case = {"domain": domain, "context": context, "batch": batch,
                        "document_ids": protocol["documents"][domain]["new_ids"][:batch], "teacher_suffix_sha256": token_digest(greed["teacher"]),
                        "native_free_greedy": greed, "free_matches": match(greed["teacher"], greed["uniform"]),
                        "fixed_teacher_prefix_matches": fixed_matches, "measurements": series,
                        "paired": paired(series, protocol["bootstrap"], batch), "gpu_after": gpu_snapshot(device)}
                result["cases"].append(case)
                save(args.report / "results.json", result)
                print("Qwen uniform native", domain, context, batch, case["paired"]["request_wall_ms"],
                      case["paired"]["decode_wall_ms_per_step"]["throughput_relative_percent"], case["free_matches"], flush=True)
    result["gpu_end"] = gpu_snapshot(device)
    save(args.report / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", default="cuda:4", choices=("cuda:4",))
    args = parser.parse_args()
    protocol, prompts = freeze(args)
    path = args.report / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Changed the registered native Qwen uniform comparison")
    if args.action == "freeze" and not path.exists():
        args.report.mkdir(parents=True, exist_ok=True)
        save(path, protocol)
    if args.action == "run":
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE or not path.exists() or (args.report / "results.json").exists():
            raise ValueError("Use the fixed CUDA workspace and a frozen fresh report directory")
        run(args, protocol, prompts)
