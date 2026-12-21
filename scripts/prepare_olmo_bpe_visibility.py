"""Export a smaller OLMo 3 vocabulary with its original BPE merge graph."""

import argparse
import gc
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import VOCAB_TENSORS, expected_logit_mass, source_plan
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers.pre_tokenizers import ByteLevel

from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

CONTROL_FIELDS = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "decoder_start_token_id",
    "forced_bos_token_id",
    "forced_eos_token_id",
    "bad_words_ids",
    "force_words_ids",
    "suppress_tokens",
    "begin_suppress_tokens",
)


def map_controls(config, map_id):
    def visit(value):
        if isinstance(value, list):
            return [visit(item) for item in value]
        return None if value is None else map_id(value)

    result = dict(config)
    for key in CONTROL_FIELDS:
        if key in config:
            result[key] = visit(config[key])
    if config.get("forced_decoder_ids") is not None:
        result["forced_decoder_ids"] = [
            [position, visit(token)] for position, token in config["forced_decoder_ids"]
        ]
    return result


def protected_ids(graph, tokenizer_config, config, generation):
    vocab = graph["model"]["vocab"]
    protected = set()

    def protect(index):
        if type(index) is not int or not 0 <= index < len(vocab):
            raise ValueError(f"Control token outside the original vocabulary: {index}")
        protected.add(index)
        return index

    for row in graph["added_tokens"]:
        if vocab.get(row["content"]) != row["id"]:
            raise ValueError("Added token does not match the original BPE vocabulary")
        protect(row["id"])
    for index, row in tokenizer_config.get("added_tokens_decoder", {}).items():
        if vocab.get(row["content"]) != int(index):
            raise ValueError("Tokenizer metadata disagrees with the original added token ID")
        protect(int(index))
    unk = graph["model"].get("unk_token")
    if unk is not None:
        protect(vocab[unk])
    map_controls(config, protect)
    map_controls(generation, protect)
    return protected


def non_ascii_byte_ids(graph):
    """Protect surfaces that may emit a non-ASCII byte in the GPT-2 ByteLevel alphabet."""
    if (graph.get("decoder") or {}).get("type") != "ByteLevel":
        raise ValueError("ASCII-only visibility requires the original ByteLevel decoder")
    literal = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    char_to_byte = {chr(byte): byte for byte in literal}
    remaining = sorted(set(range(256)) - literal)
    char_to_byte.update({chr(256 + offset): byte for offset, byte in enumerate(remaining)})
    if char_to_byte.keys() != set(ByteLevel.alphabet()):
        raise ValueError("ByteLevel alphabet differs from the GPT-2 byte mapping")
    return {index for surface, index in graph["model"]["vocab"].items()
            if any(char_to_byte.get(char, 256) >= 128 for char in surface)}


def merge_index(model):
    vocab = model["vocab"]
    if (model["type"] != "BPE" or model.get("continuing_subword_prefix")
            or model.get("end_of_word_suffix") or set(vocab.values()) != set(range(len(vocab)))):
        raise ValueError("Expected the original contiguous byte-level BPE model")
    ranks, dependencies = {}, []
    for rank, pair in enumerate(model["merges"]):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Expected an explicit pair for each BPE merge")
        left, right = pair
        piece = left + right
        if any(token not in vocab for token in (left, right, piece)):
            raise ValueError("A BPE rule is inconsistent with its vocabulary")
        output = vocab[piece]
        ranks.setdefault(output, rank)
        dependencies.append((vocab[left], vocab[right], output))
    return ranks, dependencies


def select_hidden(ranks, scores, protected, first_rank, count):
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Nonfinite head mass prior")
    eligible = [index for index, rank in ranks.items() if rank >= first_rank and index not in protected]
    if not 0 < count <= len(eligible):
        raise ValueError("Not enough unprotected late BPE outputs")
    eligible.sort(key=lambda index: (scores[index], index))
    return eligible[:count], len(eligible)


def removal_summary(removed, leaf_removed, dependencies, scores):
    flexible, leaf = set(removed), set(leaf_removed)
    if not flexible or not leaf or len(flexible) != len(removed) or len(leaf) != len(leaf_removed):
        raise ValueError("Each removal budget must contain distinct vocabulary IDs")
    original_internal = {index for left, right, _ in dependencies for index in (left, right)}

    def with_visible_parent(hidden):
        return {index for left, right, output in dependencies if output not in hidden
                for index in (left, right) if index in hidden}

    max_score = max(scores)
    normalizer = math.fsum(math.exp(score - max_score) for score in scores)

    def statistics(hidden):
        mass = math.fsum(math.exp(scores[index] - max_score) for index in hidden) / normalizer
        return {
            "original_internal_outputs": len(hidden & original_internal),
            "hidden_outputs_used_directly_by_visible_merge": len(with_visible_parent(hidden)),
            "mean_log_mass_prior": math.fsum(scores[index] for index in hidden) / len(hidden),
            "max_log_mass_prior": max(scores[index] for index in hidden),
            "removed_mass_prior_fraction": mass,
        }

    summary = {"shared_removed_ids": len(flexible & leaf),
               "flexible_only_removed_ids": len(flexible - leaf),
               "leaf_only_removed_ids": len(leaf - flexible),
               "flexible": statistics(flexible), "leaf": statistics(leaf)}
    if len(flexible) != len(leaf):
        summary["flexible_removed_count"] = len(flexible)
        summary["leaf_removed_count"] = len(leaf)
    return summary


def slice_weights(state, config, keep, expected_parameters):
    shape = (config["vocab_size"], config["hidden_size"])
    if config["tie_word_embeddings"] or any(tuple(state[key].shape) != shape for key in VOCAB_TENSORS):
        raise ValueError("Expected untied input/output rows in the original vocabulary")
    original_parameters = sum(tensor.numel() for tensor in state.values())
    index = torch.tensor(keep, dtype=torch.long)
    student = dict(state)
    for key in VOCAB_TENSORS:
        student[key] = state[key].index_select(0, index)
    parameters = sum(tensor.numel() for tensor in student.values())
    if parameters != original_parameters - 2 * shape[1] * (shape[0] - len(keep)) or parameters != expected_parameters:
        raise ValueError("Unexpected physical parameter count")
    return student, original_parameters


def audit_weights(source, student, keep):
    """Check every tensor descriptor and a same-coordinate slice of its stored values."""
    sample = sorted({i * (len(keep) - 1) // 8 for i in range(9)})
    with (safe_open(source, framework="pt") as original,
          safe_open(student, framework="pt") as exported):
        original_keys = original.keys()
        if original_keys != exported.keys():
            raise ValueError("Export changed the checkpoint tensor names")
        for key in original_keys:
            before, after = original.get_slice(key), exported.get_slice(key)
            shape = before.get_shape()
            expected = [len(keep), *shape[1:]] if key in VOCAB_TENSORS else shape
            if after.get_shape() != expected or after.get_dtype() != before.get_dtype():
                raise ValueError(f"Export changed the shape or dtype of {key}")
            if key in VOCAB_TENSORS:
                for index in sample:
                    if not torch.equal(before[keep[index], :32], after[index, :32]):
                        raise ValueError(f"Vocabulary row does not match the anchor: {key}, {index}")
            else:
                patch = tuple(slice(n // 2, min(n, n // 2 + 4)) for n in shape)
                if not torch.equal(before[patch], after[patch]):
                    raise ValueError(f"Unchanged tensor does not match the anchor: {key}")
        return {"checked_descriptors": len(original_keys),
                "body_tensor_slices": len(original_keys) - len(VOCAB_TENSORS),
                "vocabulary_rows_per_matrix": len(sample)}


def write_student(state, source, target, config, generation, keep, removed, record, start):
    if target.exists():
        raise ValueError(f"Use a new output directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    old_to_new = {old: new for new, old in enumerate(keep)}
    with tempfile.TemporaryDirectory(prefix=".export-", dir=target.parent) as scratch:
        staged = Path(scratch) / target.name
        staged.mkdir()
        dump(staged / "config.json", {**map_controls(config, old_to_new.__getitem__), "vocab_size": len(keep)})
        dump(staged / "generation_config.json", map_controls(generation, old_to_new.__getitem__))
        shutil.copyfile(source / "tokenizer.json", staged / "merge_graph.json")
        dump(staged / "visibility.json", {"student_to_graph_ids": keep})
        model = staged / "model.safetensors"
        save_file(state, model, metadata={"format": "pt"})
        model_hash = file_hash(model)
        audit = audit_weights(source / "model.safetensors", model, keep)
        dump(staged / "mapping.json", {
            **record,
            "model_sha256": model_hash,
            "tokenizer_sha256": file_hash(staged / "merge_graph.json"),
            "visibility_sha256": file_hash(staged / "visibility.json"),
            "student_to_teacher_ids": keep,
            "removed_teacher_ids": removed,
            "weight_slice_audit": audit,
            "cumulative_construction_seconds": time.perf_counter() - start,
        })
        staged.rename(target)
    return model_hash


@torch.inference_mode()
def export(plan_path, device):
    plan = source_plan(plan_path)
    source, target = Path(plan["teacher"]), Path(plan["candidates"]["flexible"])
    if target.exists():
        raise ValueError(f"Use a new output directory: {target}")
    anchor_hash = file_hash(source / "model.safetensors")
    if anchor_hash != plan["anchor_weights_sha256"]:
        raise ValueError("The original anchor checkpoint changed")
    leaf = json.loads((Path(plan["fixed_checkpoint"]) / "mapping.json").read_text())
    if (leaf["model_sha256"], leaf["parameters"]) != (plan["old_weight_sha256"], plan["expected_student_parameters"]):
        raise ValueError("The archived leaf checkpoint does not match the equal-budget plan")

    start = time.perf_counter()
    config, generation, graph, tokenizer_config = (
        json.loads((source / filename).read_text()) for filename in
        ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")
    )
    vocab_size = len(graph["model"]["vocab"])
    if (config["model_type"] != "olmo3" or config["num_attention_heads"] != config["num_key_value_heads"]
            or vocab_size != config["vocab_size"] or vocab_size != plan["graph_vocab_size"]):
        raise ValueError("The model and graph must match the pinned original OLMo 3 layout")
    protected = protected_ids(graph, tokenizer_config, config, generation)
    protect_non_ascii = plan.get("protect_non_ascii_bytes", False)
    if type(protect_non_ascii) is not bool:
        raise ValueError("protect_non_ascii_bytes must be a boolean")
    non_ascii = non_ascii_byte_ids(graph) if protect_non_ascii else set()
    protected.update(non_ascii)
    ranks, dependencies = merge_index(graph["model"])
    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(source, device)
    began = time.perf_counter()
    scores = expected_logit_mass(net, plan)
    measured = time.perf_counter() - began
    del net
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    removed, eligible = select_hidden(ranks, scores, protected, plan["first_rank"], plan["removed"])
    hidden = set(removed)
    keep = [i for i in range(vocab_size) if i not in hidden]
    if non_ascii & hidden:
        raise ValueError("The exported vocabulary hides a non-ASCII ByteLevel surface")
    state, original = slice_weights(read_weights(source), config, keep, plan["expected_student_parameters"])
    comparison = removal_summary(removed, leaf["removed_teacher_ids"], dependencies, scores)
    record = {
        "plan_sha256": file_hash(plan_path),
        "anchor_weights_sha256": anchor_hash,
        "parameters": plan["expected_student_parameters"],
        "original_parameters": original,
        "arm": "flexible",
        "calibration_tokens": 0,
        "forward_passes": 0,
        "backward_steps": 0,
        "mass_estimation_seconds": measured,
        "original_graph_vocabulary": vocab_size,
        "original_graph_merges": len(dependencies),
        "removed_rules": 0,
        "eligible_vocabulary": eligible,
        "protected_vocabulary": len(protected),
        "leaf_comparison": comparison,
    }
    if protect_non_ascii:
        record["ascii_guard"] = {
            "non_ascii_or_unmapped_graph_ids": len(non_ascii),
            "protected_graph_ids_in_rank_pool": sum(ranks.get(i, -1) >= plan["first_rank"] for i in non_ascii),
            "remaining_non_ascii_or_unmapped_graph_ids": len(non_ascii - hidden),
            "hidden_non_ascii_or_unmapped_graph_ids": len(non_ascii & hidden),
            "exporter_sha256": file_hash(Path(__file__)),
        }
    fingerprint = write_student(state, source, target, config, generation, keep, removed, record, start)
    print("flexible", plan["expected_student_parameters"], fingerprint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    export(args.plan, args.device)
