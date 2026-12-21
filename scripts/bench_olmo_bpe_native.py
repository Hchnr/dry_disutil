"""Pair original-text prefill and native KV-cache decoding on resident checkpoints."""

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import tokenizers
import torch
import transformers
from safetensors import safe_open
from tokenizers import Tokenizer

from compression_nll import load_checkpoint
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope


REPORT = Path("reports/query_compact/olmo3_bpe_joint_frontier/12288")
ARMS = ("decoder", "joint")
VOCAB = ("model.embed_tokens.weight", "lm_head.weight")
DATA = {
    "pg19": Path("data/pg19/wiki_pg19_validation.jsonl"),
    "c4": Path("data/compression_cross_domain/wiki_c4_validation.jsonl"),
}
INPUT_BYTES = (1024, 8192)
STEADY_STEPS = 32
WARMUP = 2
REPEATS = 8


def audit_pair(folders, plan):
    receipts = {arm: json.loads((path / "mapping.json").read_text()) for arm, path in folders.items()}
    metadata = {arm: json.loads((path / "config.json").read_text()) for arm, path in folders.items()}
    indexed_config = {"vocab_size", "bos_token_id", "eos_token_id", "pad_token_id"}
    body_config = [{key: value for key, value in metadata[arm].items() if key not in indexed_config} for arm in ARMS]
    if body_config[0] != body_config[1]:
        raise ValueError("Non-vocabulary model configuration differs across the benchmark models")
    if any(sha256(folders[arm] / "model.safetensors") != receipts[arm]["model_sha256"] for arm in ARMS):
        raise ValueError("Weights disagree with their construction receipts")
    if receipts["decoder"]["parameters"] - receipts["joint"]["parameters"] != (
        2 * metadata["decoder"]["hidden_size"] * plan["removed"]
    ):
        raise ValueError("Unexpected physical parameter delta")
    ids = torch.tensor(receipts["joint"]["student_to_teacher_ids"])
    with (safe_open(folders["decoder"] / "model.safetensors", framework="pt") as a,
          safe_open(folders["joint"] / "model.safetensors", framework="pt") as b):
        if a.keys() != b.keys():
            raise ValueError("Tensor names differ across the benchmark models")
        for name in a.keys():
            expected = a.get_tensor(name)
            if name in VOCAB:
                expected = expected.index_select(0, ids)
            actual = b.get_tensor(name)
            if expected.dtype != actual.dtype or not torch.equal(expected, actual):
                raise ValueError(f"The joint model differs from an exact vocabulary slice at {name}")
        body_tensors = len(a.keys()) - len(VOCAB)
    return receipts, body_tensors


def gpu_snapshot(device):
    index = device.index
    fields = "name,driver_version,utilization.gpu,memory.used,clocks.sm,temperature.gpu"
    request = ["nvidia-smi", f"--id={index}", "--format=csv,noheader"]
    return {
        "fields": fields,
        "values": subprocess.check_output(
            [*request, f"--query-gpu={fields}"], text=True
        ).strip(),
        "processes": subprocess.check_output(
            [*request, "--query-compute-apps=pid,process_name,used_memory"], text=True
        ).splitlines(),
    }


def prompts():
    for cohort, path in DATA.items():
        books = [row for row in read_jsonl(path) if len(row["text"].encode("utf8")) >= max(INPUT_BYTES)][:2]
        if len(books) != 2:
            raise ValueError(f"Not enough original text in {cohort}")
        for book in books:
            for byte_limit in INPUT_BYTES:
                text = book["text"].encode("utf8")[:byte_limit].decode("utf8", errors="ignore")
                yield cohort, book["id"], byte_limit, text


def measure(model, tokenizer, text, expected_ids, device):
    """Follow eval_run.benchmark's batch-1 native KV and last-logit path."""
    start, prefetched, first, decode_start, end = (torch.cuda.Event(enable_timing=True) for _ in range(5))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    resident_bytes = torch.cuda.memory_allocated(device)
    request_start = time.perf_counter()
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    tokenize_end = time.perf_counter()
    if ids != expected_ids:
        raise ValueError("Unexpected native tokenizer output")
    tokens = torch.tensor([[model.config.eos_token_id, *ids]], device=device)
    torch.cuda.synchronize(device)
    model_start = time.perf_counter()
    start.record()
    out = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
    prefetched.record()
    token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    first.record()
    first_id = token.item()
    first_time = time.perf_counter()
    generated = []
    decode_start.record()
    for _ in range(STEADY_STEPS):
        out = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated.append(token)
    end.record()
    end.synchronize()
    done = time.perf_counter()
    output = tokenizer.decode([first_id, *torch.cat(generated, dim=1)[0].tolist()], skip_special_tokens=False)
    return {
        "tokenizer_cpu_ms": (tokenize_end - request_start) * 1e3,
        "prefill_cuda_ms": start.elapsed_time(prefetched),
        "first_token_cuda_ms": start.elapsed_time(first),
        "first_token_model_wall_ms": (first_time - model_start) * 1e3,
        "first_token_request_wall_ms": (first_time - request_start) * 1e3,
        "decode_cuda_ms_per_step": decode_start.elapsed_time(end) / STEADY_STEPS,
        "decode_wall_ms_per_step": (done - first_time) * 1e3 / STEADY_STEPS,
        "decode_tokens_per_second": STEADY_STEPS / (done - first_time),
        "scratch_peak_bytes": torch.cuda.max_memory_allocated(device) - resident_bytes,
        "output_sha256": hashlib.sha256(output.encode("utf8")).hexdigest(),
        "output_bytes": len(output.encode("utf8")),
    }


def summarize(samples):
    numeric = [key for key in samples[0]["decoder"] if key != "output_sha256"]
    medians = {arm: {key: statistics.median(pair[arm][key] for pair in samples) for key in numeric} for arm in ARMS}
    relative = {key: statistics.median(
        100 * (pair["joint"][key] / pair["decoder"][key] - 1) for pair in samples
    ) for key in numeric if key.endswith(("_ms", "_step", "_second"))}
    same_output = all(pair["decoder"]["output_sha256"] == pair["joint"]["output_sha256"] for pair in samples)
    return {"medians": medians, "paired_joint_change_percent": relative, "generates_same_bytes": same_output}


@torch.inference_mode()
def run(args):
    plan = json.loads((REPORT / "plan.json").read_text())
    qualification = json.loads((REPORT / "holdout_vs_dense_decision.json").read_text())
    if not qualification["admitted"] or qualification["plan_sha256"] != sha256(REPORT / "plan.json"):
        raise ValueError("The native BPE candidate must be the quality-confirmed arm")
    if any(sha256(path) != plan["checksums"][str(path)] for path in DATA.values()):
        raise ValueError("Changed original-text input")
    folders = {"decoder": Path(plan["teacher"]), "joint": Path(plan["candidates"]["weight"])}
    receipts, body_tensors = audit_pair(folders, plan)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    models = {arm: load_checkpoint(path, device) for arm, path in folders.items()}
    toks = {arm: Tokenizer.from_file(str(path / "tokenizer.json")) for arm, path in folders.items()}
    for arm, model in models.items():
        param = sum(t.numel() for t in model.parameters())
        if (model.dtype != torch.bfloat16 or param != receipts[arm]["parameters"]
                or model.config._attn_implementation != "sdpa"
                or toks[arm].get_vocab_size() != model.config.vocab_size
                or toks[arm].token_to_id("<|endoftext|>") != model.config.eos_token_id):
            raise ValueError(f"Unexpected runtime for {arm}")
    torch.cuda.synchronize(device)
    result = {
        "models": {arm: {"path": str(path), "weights_sha256": receipts[arm]["model_sha256"],
                         "tokenizer_sha256": sha256(path / "tokenizer.json"), "parameters": receipts[arm]["parameters"],
                         "vocabulary": models[arm].config.vocab_size} for arm, path in folders.items()},
        "identical_body_tensors": body_tensors,
        "exact_embedding_and_head_row_slice": True,
        "data_sha256": {str(path): sha256(path) for path in DATA.values()},
        "sources_sha256": {str(path): sha256(path) for path in
                           (Path(__file__), Path("scripts/compression_nll.py"), Path("src/drydistill/olmo_rope.py"),
                            Path("src/drydistill/width_search.py"), Path("src/drydistill/eval_run.py"),
                            REPORT / "plan.json", REPORT / "holdout_vs_dense_decision.json")},
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "device": str(device),
        "settings": {"batch": 1, "dtype": "bfloat16", "attention": "sdpa", "cache": "native dynamic",
                     "prefill_bytes": INPUT_BYTES, "decode_steps_after_first": STEADY_STEPS,
                     "warmup_pairs_per_prefix": WARMUP, "measured_pairs_per_prefix": REPEATS,
                     "model_order": "alternating AB/BA", "warm_native_tokenizers": True},
        "two_models_resident_bytes": torch.cuda.memory_allocated(device),
        "initial_gpu": gpu_snapshot(device),
        "records": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(olmo_layer_rope(model, enabled=True))
        for index, (cohort, doc, limit, text) in enumerate(prompts()):
            token_ids = {arm: tok.encode(text, add_special_tokens=False).ids for arm, tok in toks.items()}
            if any(tok.decode(token_ids[arm], skip_special_tokens=False) != text for arm, tok in toks.items()):
                raise ValueError(f"Original UTF-8 bytes did not roundtrip for {doc}")
            samples = []
            for rep in range(WARMUP + REPEATS):
                order = ARMS if (rep + index) % 2 == 0 else ARMS[::-1]
                sample = {arm: measure(models[arm], toks[arm], text, token_ids[arm], device) for arm in order}
                if rep >= WARMUP:
                    samples.append({"order": order, **sample})
            summary = summarize(samples)
            result["records"].append({
                "cohort": cohort, "document": doc, "byte_limit": limit, "original_bytes": len(text.encode("utf8")),
                "text_sha256": hashlib.sha256(text.encode("utf8")).hexdigest(),
                "text_tokens": {arm: len(ids) for arm, ids in token_ids.items()},
                "requests": samples, **summary, "gpu_after": gpu_snapshot(device),
            })
            save(args.output, result)
            print(cohort, doc, limit, {arm: len(ids) for arm, ids in token_ids.items()},
                  summary["paired_joint_change_percent"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
