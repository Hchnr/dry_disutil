"""Time the frozen multilingual Qwen entity in the existing native inference path."""

import argparse
import os
import statistics
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer

from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_ffn_uniform_native import METRICS, timed_request, token_digest
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from score_qwen15b_tied_tail import candidate, hash_weight, read

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_subspace import restore_subspace_vocabulary


STUDY = Path("reports/query_compact/qwen15b_multilingual_ffn")
OLDER = STUDY.with_name("qwen15b_multilingual_subspace")
REPORT = STUDY / "native_runtime"
ARMS = ("teacher", "exact_vocab", "same_vocab_english_ffn", "balanced_response")
CONTEXTS, PREDICTIONS, WARMUP, REPEATS = (64, 192), 32, 4, 12
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
PAIRS = (("balanced_response", "teacher"), ("balanced_response", "exact_vocab"),
         ("balanced_response", "same_vocab_english_ffn"), ("same_vocab_english_ffn", "exact_vocab"))


def register(args):
    p_path, c_path, old_path = STUDY / "plan.json", STUDY / "construction.json", OLDER / "construction.json"
    plan, build, older = map(read, (p_path, c_path, old_path))
    if build["plan_sha256"] != sha256(p_path) or build["parameters"]["balanced_response"] != 1_519_797_248:
        raise ValueError("Expected the frozen 1.549319% balanced Qwen checkpoint")
    work = Path(plan["work"])
    models = {"teacher": plan["source"], "exact_vocab": str(Path(plan["old_model"]).with_name("restored_ffn_control")),
              "same_vocab_english_ffn": plan["old_model"], "balanced_response": str(work / "balanced_response")}
    files = {"teacher": plan["source_sha256"], "exact_vocab": older["weights"]["restored_ffn_control"],
             "same_vocab_english_ffn": plan["old_files"], "balanced_response": build["files"]["balanced_response"]}
    totals = {"teacher": plan["teacher_parameters"], "exact_vocab": older["parameters"]["restored_ffn_control"],
              **{arm: build["parameters"][arm] for arm in ARMS[2:]}}
    tokenizer_file = Path(models["teacher"]) / "tokenizer.json"
    if sha256(tokenizer_file) != files["teacher"]["tokenizer.json"] or any(
            entry["tokenizer.json"] != files["teacher"]["tokenizer.json"] for entry in files.values()):
        raise ValueError("Expected one common, exact original tokenizer")
    tok = Tokenizer.from_file(str(tokenizer_file))
    documents, inputs = {}, {}
    for language in ("en", "ru"):
        corpus = plan["new_opus"][language]
        path = Path(corpus["path"])
        original = corpus["selection"][0]
        if sha256(path) != corpus["sha256"]:
            raise ValueError(f"Changed raw language corpus: {language}")
        row, = [row for row in read_jsonl(path) if row["id"] == original["id"]]
        ids = tok.encode(row["text"], add_special_tokens=False).ids[:plan["new_opus_max_tokens"]]
        if token_digest(ids) != original["tokens_sha256"] or len(ids) < max(CONTEXTS) + PREDICTIONS:
            raise ValueError(f"Changed or insufficient fixed token stream: {language}")
        inputs[language] = ids
        documents[language] = {"path": str(path), "sha256": corpus["sha256"], "id": row["id"],
            "full_ids_sha256": token_digest(ids), "tokens": len(ids), "timed_ids": {
                str(n): {"prefix_sha256": token_digest(ids[:n]), "true_continuation_sha256": token_digest(ids[n:n + PREDICTIONS])}
                for n in CONTEXTS}}
    imports = (Path(__file__), *map(Path, ("scripts/bench_olmo_bpe_native.py", "scripts/bench_qwen15b_ffn_uniform_native.py",
        "scripts/bench_qwen15b_vocab_runtime.py", "scripts/compression_nll.py", "scripts/score_qwen15b_tied_tail.py",
        "src/drydistill/qwen_vocab_subspace.py", "src/drydistill/qwen_tied_tail.py", "src/drydistill/eval_run.py")))
    protocol = {"device": args.device, "models": models, "files": files, "parameters": totals, "documents": documents,
                "registered_quality": {str(f): sha256(f) for f in (p_path, c_path, old_path)},
                "sources": {str(f): sha256(f) for f in imports},
                "settings": {"dtype": "bfloat16", "attention": "stock Qwen SDPA", "batch": 1, "cache": "native DynamicCache",
                    "contexts": list(CONTEXTS), "predictions": PREDICTIONS, "warmup": WARMUP, "repeats": REPEATS,
                    "continuation": "real subsequent tokens from same document, identical each arm; argmax is not fed back",
                    "order": [list(x) for x in ORDER], "arms": list(ARMS), "cache_probe_offsets": [0, 1, 15, 31]},
                "bootstrap": {"replicates": 10000, "seed": 20261219}}
    return protocol, inputs


def storage_bytes(tensors):
    storage = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes() for tensor in tensors}
    return sum(storage.values())


def load_models(protocol, device):
    models, memory = {}, {}
    for arm in ARMS:
        path = Path(protocol["models"][arm])
        if any(hash_weight(path / name) != expected for name, expected in protocol["files"][arm].items()):
            raise ValueError(f"Changed checkpoint component: {arm}")
        before = torch.cuda.memory_allocated(device)
        if arm == "exact_vocab":
            model = candidate(path, device, "logical")
        else:
            model = load_checkpoint(path, device)
            if arm != "teacher":
                model = restore_subspace_vocabulary(model, path)
        torch.cuda.synchronize(device)
        if (type(model).__name__ != "Qwen2ForCausalLM" or model.dtype != torch.bfloat16
                or model.config._attn_implementation != "sdpa" or model.config.vocab_size != 151936
                or model.lm_head.weight is not model.get_input_embeddings().weight
                or sum(p.numel() for p in model.parameters()) != protocol["parameters"][arm]
                or {layer.mlp.down_proj.in_features for layer in model.model.layers} != {8960 if arm == "teacher" else 8896}):
            raise ValueError(f"Unexpected native Qwen layout: {arm}")
        memory[arm] = {"resident_allocated_bytes": torch.cuda.memory_allocated(device) - before,
                       "parameters_bytes": storage_bytes(model.parameters()),
                       "model_tensor_storage_bytes": storage_bytes([*model.parameters(), *model.buffers()]),
                       "on_disk_weight_bytes": sum((path / f).stat().st_size for f in protocol["files"][arm] if f.endswith(".safetensors"))}
        models[arm] = model
        print("loaded", arm, memory[arm], flush=True)
    return models, memory


def probe(model, stream, context):
    previous, checks = None, []
    for offset in range(PREDICTIONS):
        start = context + offset
        new = stream[:, start - 1:start] if offset else stream[:, :context]
        cached = model(input_ids=new, past_key_values=previous, use_cache=True, logits_to_keep=1)
        previous = cached.past_key_values
        if offset not in (0, 1, 15, 31):
            continue
        plain = model(input_ids=stream[:, :start], use_cache=False, logits_to_keep=1)
        a, b = cached.logits.float(), plain.logits.float()
        if a.size(-1) != 151936 or a.shape != b.shape or not (a.isfinite().all() and b.isfinite().all()):
            raise ValueError("Mismatched or nonfinite cached native logits")
        absolute = (a - b).abs()
        checks.append({"offset": offset, "top1_match": bool((a.argmax(-1) == b.argmax(-1)).all()),
                       "max_abs_logit_delta": float(absolute.max()), "rms_logit_delta": float(absolute.square().mean().sqrt()),
                       "cache_length": previous.get_seq_length()})
        if checks[-1]["cache_length"] != start:
            raise ValueError("Native DynamicCache did not advance by the actual input length")
    return checks


def summarize(samples, bootstrap):
    medians = {arm: {metric: statistics.median(row[arm][metric] for row in samples) for metric in METRICS} for arm in ARMS}
    pairs = {}
    for a, b in PAIRS:
        pairs[f"{a}_vs_{b}"] = {}
        for metric in METRICS:
            changes = [100 * (row[a][metric] / row[b][metric] - 1) for row in samples]
            pairs[f"{a}_vs_{b}"][metric] = {"median_percent": statistics.median(changes), "paired_ci95": interval(changes, bootstrap)}
    return {"medians": medians, "pairs": pairs}


@torch.inference_mode()
def run(args, protocol, inputs):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    free, total = torch.cuda.mem_get_info(device)
    if free < 2 * sum(protocol["parameters"].values()) + (3 << 30):
        raise ValueError(f"Insufficient real device memory for resident models and request workspace: {free}")
    result = {"protocol_sha256": sha256(args.report / "protocol.json"), "torch": torch.__version__,
              "transformers": transformers.__version__, "gpu_start": gpu_snapshot(device),
              "initial_available_bytes": free, "device_capacity_bytes": total, "cases": []}
    models, result["model_memory"] = load_models(protocol, device)
    for language, tokens in inputs.items():
        for context in CONTEXTS:
            stream = torch.tensor([tokens[:context + PREDICTIONS]], device=device)
            x = stream[:, :context].contiguous()
            suffix = [stream[:, i:i + 1].contiguous() for i in range(context, context + PREDICTIONS - 1)]
            masks = [torch.ones((1, context + n), dtype=torch.long, device=device) for n in range(PREDICTIONS)]
            checks = {arm: probe(models[arm], stream, context) for arm in ARMS}
            samples = []
            for rotation in range(WARMUP + REPEATS):
                order = [ARMS[i] for i in ORDER[(rotation + len(result["cases"])) % len(ORDER)]]
                row = {"order": order}
                for arm in order:
                    model = models[arm]
                    row[arm] = timed_request(model, x, suffix, masks, model.config.eos_token_id, device)
                if rotation >= WARMUP:
                    samples.append(row)
            data = {"language": language, "document_id": protocol["documents"][language]["id"], "context": context, "cache_probe": checks,
                    "samples": samples, "timings": summarize(samples, protocol["bootstrap"]), "gpu_after": gpu_snapshot(device)}
            result["cases"].append(data)
            save(args.report / "results.json", result)
            print(language, context, {pair: metrics["request_wall_ms"] for pair, metrics in data["timings"]["pairs"].items()}, flush=True)
    result["gpu_end"] = gpu_snapshot(device)
    save(args.report / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:5", choices=("cuda:5",))
    parser.add_argument("--report", default=REPORT, type=Path)
    args = parser.parse_args()
    frozen, sequences = register(args)
    lock = args.report / "protocol.json"
    if lock.exists() and read(lock) != frozen:
        raise ValueError("Frozen runtime protocol changed")
    if args.action == "freeze" and not lock.exists():
        args.report.mkdir(parents=True, exist_ok=True)
        save(lock, frozen)
    if args.action == "run":
        if not lock.exists() or (args.report / "results.json").exists() or os.environ.get("HF_HUB_OFFLINE") != "1":
            raise ValueError("Use a frozen fresh report and stay in the local native inference path")
        run(args, frozen, sequences)
