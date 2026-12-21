"""Reload the standalone full-ID factor checkpoints and verify native Qwen decoding."""

import argparse
import fcntl
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts import eval_qwen05_full_id_factor_vocabulary as experiment
from scripts.ifeval_run import sha, verify


PROMPTS = (
    "The morning rain cleared. 水面很平静，我们沿着湖边走。 بعد الظهر ذهبنا إلى المتحف.",
    "Ichnology and antidisestablishmentarianism. 生僻字：龘靐齉齾。 اللغة العربية الفصحى.",
    "What can we learn from this? 今天天氣很好。 كيف يمكننا أن نفهم ذلك؟",
)


def shape(tensor):
    return list(tensor.shape)


@torch.inference_mode()
def check_model(folder, record, source_tokenizer, device):
    verify(folder / "factor_vocabulary.json", record["storage_manifest_sha256"])
    stored = experiment.read(folder / "factor_vocabulary.json")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = experiment.load_factorized_qwen(folder, device)
    embedding, output = model.get_input_embeddings(), model.get_output_embeddings()
    tensor_names = tuple(record["physical_factor_tensor_shapes"])
    exact = set(stored["exact_logical_ids"])
    cases = []
    for prompt in PROMPTS:
        source = source_tokenizer(prompt, add_special_tokens=False)["input_ids"]
        reloaded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        if reloaded.input_ids[0].tolist() != source:
            raise ValueError("Native AutoTokenizer returned different original logical IDs")
        x = reloaded.input_ids.to(device)
        attention = reloaded.attention_mask.to(device)
        prefill = model(x, attention_mask=attention, use_cache=True)
        raw = prefill.logits
        cache = prefill.past_key_values
        cache_original = int(cache.get_seq_length())
        greedy = raw[:, -1].argmax(dim=-1, keepdim=True)
        next_mask = torch.cat((attention, torch.ones_like(greedy)), dim=1)
        cached = model(greedy, attention_mask=next_mask, past_key_values=cache, use_cache=True)
        full = model(torch.cat((x, greedy), dim=1), attention_mask=next_mask, use_cache=False)
        generated = model.generate(x, attention_mask=attention, max_new_tokens=2, do_sample=False)
        incremental = cached.logits[:, -1]
        contiguous = full.logits[:, -1]
        direct_next = [int(greedy[0, 0]), int(incremental.argmax(dim=-1)[0])]
        actual_next = generated[:, x.shape[1]:].flatten().tolist()
        if (shape(raw) != [1, x.shape[1], experiment.V] or raw.dtype != torch.bfloat16
                or shape(cached.logits) != [1, 1, experiment.V] or cached.logits.dtype != torch.bfloat16
                or not torch.isfinite(raw).all() or not torch.isfinite(incremental).all()
                or cache_original != x.shape[1] or cache.get_seq_length() != x.shape[1] + 1
                or actual_next != direct_next[:len(actual_next)] or not actual_next):
            raise ValueError("Normal cache or greedy generation failed")
        top2 = incremental.float().topk(2, dim=-1).values[0]
        first_cache_layer = cache.layers[0]
        cases.append({
            "prompt": prompt,
            "original_native_ids": source,
            "prompt_exact_positions": sum(i in exact for i in source),
            "prompt_factored_positions": sum(i not in exact for i in source),
            "prefill_logits_shape": shape(raw),
            "cached_logits_shape": shape(cached.logits),
            "cache_length_after_one_step": int(cache.get_seq_length()),
            "cache_key_shape_layer_0": shape(first_cache_layer.keys),
            "cache_value_shape_layer_0": shape(first_cache_layer.values),
            "cache_key_dtype_layer_0": str(first_cache_layer.keys.dtype),
            "cached_vs_contiguous_logit_max_abs": float((incremental.float() - contiguous.float()).abs().max()),
            "cached_vs_contiguous_top1_equal": bool(incremental.argmax() == contiguous.argmax()),
            "cached_greedy_margin": float(top2[0] - top2[1]),
            "generated_ids": actual_next,
        })
    if stored["exact_count"] and not (any(c["prompt_exact_positions"] for c in cases)
                                      and any(c["prompt_factored_positions"] for c in cases)):
        raise ValueError("The hybrid verification did not exercise both input paths")
    return {
        "artifact_manifest_sha256": record["storage_manifest_sha256"],
        "actual_parameter_count": sum(p.numel() for p in model.parameters()),
        "same_parameter_instance_at_input_and_head": {
            k: getattr(embedding, k) is getattr(output, k) for k in tensor_names
        },
        "native_tokenizer_matches_original": True,
        "cases": cases,
    }


def run(gpu):
    manifest = experiment.ROOT / "artifacts.json"
    frozen = experiment.read(manifest)
    original = AutoTokenizer.from_pretrained(experiment.base.SOURCE, local_files_only=True)
    device = f"cuda:{gpu}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        result = {}
        for role, record in frozen["models"].items():
            result[role] = check_model(Path(record["path"]), record, original, device)
            print("Verified native generate and cache", role, flush=True)
    file = experiment.ROOT / "native_probe.json"
    experiment.seal(file, {
        "probe_source_sha256": sha(Path(__file__)),
        "loader_source_sha256": sha(Path(experiment.__file__)),
        "artifacts_sha256": sha(manifest),
        "roles": result,
    })
    print(sha(file), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default=5, type=int)
    args = parser.parse_args()
    torch.set_num_threads(6)
    run(args.gpu)
