"""Pair the dense teacher and two numerically equal compact Qwen output paths."""

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from score_qwen15b_tied_tail import candidate, hash_weight, read
from tokenizers import Tokenizer
from torch.nn.functional import linear
from transformers import GenerationConfig

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.qwen_logical_head_triton import TritonLogicalOutput

STUDY = Path("reports/query_compact/qwen15b_full_vocab_dedup")
REPORT = STUDY / "native_runtime"
DATA = {"pg19": Path("data/pg19/wiki_pg19_validation.jsonl"),
        "c4": Path("data/compression_cross_domain/wiki_c4_validation.jsonl")}
ARMS = ("teacher", "compact_torch", "compact_triton")
METRICS = ("generate_wall_ms", "generate_cuda_ms", "prefill_cuda_ms", "generate_peak_extra_bytes")


def plan(args):
    study_path, construction_path, quality_path = (STUDY / name for name in ("plan.json", "construction.json", "general_quality/protocol.json"))
    study, physical, quality = map(read, (study_path, construction_path, quality_path))
    if quality["model_paths"]["logical"] != physical["model_path"] or study["parameters"] != quality["parameters"]["logical"]:
        raise ValueError("The runtime benchmark requires the same model as the frozen quality gate")
    tokenizer = Tokenizer.from_file(str(Path(study["source"]) / "tokenizer.json"))
    corpora, sequences = {}, {}
    for cohort, path in DATA.items():
        selected = []
        for book in read_jsonl(path):
            if len(book["text"]) < 2048:
                continue
            tokens = tokenizer.encode(book["text"], add_special_tokens=False).ids
            if len(tokens) >= 2048:
                selected.append((book["id"], tokens))
            if len(selected) == 2:
                break
        if len(selected) != 2:
            raise ValueError(f"Unavailable fixed 2048-token real documents for {cohort}")
        corpora[cohort] = {"data": str(path), "sha256": sha256(path), "ids": [name for name, _ in selected]}
        sequences[cohort] = [tokens for _, tokens in selected]
    source = (Path(__file__), Path("scripts/score_qwen15b_tied_tail.py"), Path("scripts/compression_nll.py"),
              Path("src/drydistill/qwen_tied_tail.py"), Path("src/drydistill/qwen_logical_head_triton.py"))
    return {"device": args.device, "models": quality["model_paths"], "parameters": quality["parameters"], "arms": list(ARMS),
            "files": quality["frozen_files"], "data": corpora, "sources": {str(path): sha256(path) for path in source},
            "registrations": {str(path): sha256(path) for path in (study_path, construction_path, quality_path)},
            "requests": {"contexts": [512, 2048], "batches": [1, 2], "min_max_generated_tokens": 32,
                         "dtype": "bfloat16", "attention": "native SDPA", "cache": "native dynamic",
                         "warmup_rounds": 2, "measured_rounds": 9, "order": "rotate arms and reverse every three rounds",
                         "initial_token": "native EOS before real unmodified token prefix",
                         "timing": "wall and CUDA event around native generate; independent prefill with one-logit output"},
            "kernel_probe_rows": [1, 2, 32, 256], "bootstrap": {"replicates": 10000, "seed": 20261218}}, sequences


def tick(function, device):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize(device)
    before = time.perf_counter()
    start.record()
    result = function()
    end.record()
    end.synchronize()
    return result, start.elapsed_time(end), 1000 * (time.perf_counter() - before)


def measure(model, inputs, mask, device, generation):
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    sequence, cuda, wall = tick(lambda: model.generate(input_ids=inputs, attention_mask=mask,
                                                      generation_config=generation), device)
    extra = torch.cuda.max_memory_allocated(device) - before
    output = sequence[:, inputs.size(1):].tolist()
    del sequence
    expected = generation.max_new_tokens
    if any(len(row) != expected for row in output):
        raise ValueError("Native greedy generation returned variable-length output")
    prefill, ttft, _ = tick(lambda: model(input_ids=inputs, attention_mask=mask, use_cache=True, logits_to_keep=1), device)
    if not prefill.logits.isfinite().all():
        raise ValueError("Nonfinite native prefill logits")
    return {"generate_cuda_ms": cuda, "generate_wall_ms": wall, "prefill_cuda_ms": ttft,
            "generate_peak_extra_bytes": extra, "generated_ids": output}


def interval(values, bootstrap):
    rng = np.random.default_rng(bootstrap["seed"])
    indices = rng.integers(0, len(values), size=(bootstrap["replicates"], len(values)))
    draws = np.median(np.asarray(values)[indices], axis=1)
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def summary(records, bootstrap):
    medians = {arm: {metric: statistics.median(record[arm][metric] for record in records) for metric in METRICS}
               for arm in ARMS}
    pairs = {}
    for current, reference in (("compact_torch", "teacher"), ("compact_triton", "teacher"), ("compact_triton", "compact_torch")):
        results = {}
        for key in METRICS:
            changes = [100 * (r[current][key] / r[reference][key] - 1) for r in records]
            results[key] = {"median_percent": statistics.median(changes), "paired_ci95": interval(changes, bootstrap)}
        pairs[f"{current}_vs_{reference}"] = {"measurements": results,
                                              "identical_generation_rounds": sum(r[current]["generated_ids"] == r[reference]["generated_ids"] for r in records)}
    return {"medians": medians, "pairs": pairs}


def expansion_probe(student, original, optimized, ids, device, row_counts, bootstrap):
    hidden = student.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    checks = []
    for rows in row_counts:
        x = hidden[-rows:].contiguous()
        logits = linear(x, original.weight)
        functions = {"compact_torch": lambda: logits.index_select(-1, original.logical_rows),
                     "compact_triton": lambda: optimized.expand(logits)}
        if not original(x).view(torch.int16).equal(optimized(x).view(torch.int16)):
            raise ValueError(f"Optional gather changed actual BF16 logits at {rows} rows")
        samples = []
        for turn in range(11):
            arms = tuple(functions) if turn % 2 == 0 else tuple(reversed(functions))
            costs = {}
            for role in arms:
                def loop():
                    for _ in range(64):
                        last = functions[role]()
                    return last

                _, elapsed, _ = tick(loop, device)
                costs[role] = 1000 * elapsed / 64
            if turn >= 2:
                samples.append(costs)
        changes = [100 * (r["compact_triton"] / r["compact_torch"] - 1) for r in samples]
        checks.append({"rows": rows, "bitwise": True, "rounds_us": samples,
                       "median_us": {role: statistics.median(r[role] for r in samples) for role in functions},
                       "triton_relative_percent": statistics.median(changes), "paired_ci95": interval(changes, bootstrap)})
    return checks


@torch.inference_mode()
def run(args, registered, sequences):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    models, resident = {}, {}
    for role, directory in registered["models"].items():
        checkpoint = Path(directory)
        if any(hash_weight(checkpoint / name) != item["sha256"] for name, item in registered["files"][role].items()):
            raise ValueError(f"Changed fixed model for {role}")
        before = torch.cuda.memory_allocated(device)
        model = load_checkpoint(checkpoint, device) if role == "teacher" else candidate(checkpoint, device, "logical")
        torch.cuda.synchronize(device)
        resident[role] = torch.cuda.memory_allocated(device) - before
        if (sum(p.numel() for p in model.parameters()) != registered["parameters"][role] or model.dtype != torch.bfloat16
                or model.config._attn_implementation != "sdpa" or model.config.vocab_size != 151936):
            raise ValueError(f"Wrong native precision, layout or vocabulary: {role}")
        models[role] = model
    teacher, student = models["teacher"], models["logical"]
    original = student.lm_head
    before = torch.cuda.memory_allocated(device)
    optimized = TritonLogicalOutput(original)
    torch.cuda.synchronize(device)
    resident["optional_int32_indices"] = torch.cuda.memory_allocated(device) - before
    size = registered["requests"]
    seeds = sequences["pg19"][0][:511]
    eos = teacher.config.eos_token_id
    used = torch.tensor([[eos, *seeds]], device=device)
    result = {"protocol_sha256": sha256(args.report / "protocol.json"), "torch": torch.__version__,
              "transformers": transformers.__version__, "resident_allocated_bytes": resident,
              "start_gpu": gpu_snapshot(device), "records": [],
              "expansion_microbench": expansion_probe(student, original, optimized, used, device,
                                                     registered["kernel_probe_rows"], registered["bootstrap"])}
    generation = GenerationConfig(max_new_tokens=size["min_max_generated_tokens"], min_new_tokens=size["min_max_generated_tokens"],
                                  do_sample=False, use_cache=True, pad_token_id=eos, eos_token_id=eos, cache_implementation="dynamic")
    case = 0
    for domain, ids in sequences.items():
        for context in size["contexts"]:
            for batch in size["batches"]:
                x = torch.tensor([[eos, *row[:context - 1]] for row in ids[:batch]], device=device)
                mask = torch.ones_like(x)
                records = []
                for turn in range(size["warmup_rounds"] + size["measured_rounds"]):
                    offset = (turn + case) % len(ARMS)
                    order = ARMS[offset:] + ARMS[:offset]
                    if (turn // len(ARMS)) % 2:
                        order = order[::-1]
                    entry = {"order": order}
                    for arm in order:
                        if arm != "teacher":
                            student.set_output_embeddings(original if arm == "compact_torch" else optimized)
                        net = teacher if arm == "teacher" else student
                        entry[arm] = measure(net, x, mask, device, generation)
                    if entry["compact_torch"]["generated_ids"] != entry["compact_triton"]["generated_ids"]:
                        raise ValueError("The bitwise gather optimization changed greedy token IDs")
                    if turn >= size["warmup_rounds"]:
                        records.append(entry)
                result["records"].append({"domain": domain, "batch": batch, "context": context,
                                          "documents": registered["data"][domain]["ids"][:batch], "measurements": records,
                                          **summary(records, registered["bootstrap"]), "gpu_after": gpu_snapshot(device)})
                save(args.report / "results.json", result)
                latest = result["records"][-1]
                print("Qwen native request", domain, context, batch,
                      {role: stats["measurements"]["generate_wall_ms"] for role, stats in latest["pairs"].items()}, flush=True)
                case += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    options = parser.parse_args()
    frozen, texts = plan(options)
    protocol = options.report / "protocol.json"
    if protocol.exists() and read(protocol) != frozen:
        raise ValueError("The already registered Qwen benchmark changed")
    if options.action == "freeze" and not protocol.exists():
        options.report.mkdir(parents=True, exist_ok=True)
        save(protocol, frozen)
    if options.action == "run":
        if not protocol.exists() or (options.report / "results.json").exists():
            raise ValueError("The benchmark requires a frozen protocol and a fresh result")
        run(options, frozen, texts)
