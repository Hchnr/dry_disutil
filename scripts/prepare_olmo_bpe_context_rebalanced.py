"""Restore exact FFN channels and extend the frozen contextual ASCII deletion order."""

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import VOCAB_TENSORS, expected_logit_mass, source_plan
from prepare_olmo_bpe_context_risk import calibration_inputs, context_risk, deletion_risk, forced_splits
from prepare_olmo_bpe_semantic_guard import mask_statistics, normalized_log_mass
from prepare_olmo_bpe_visibility import (
    merge_index,
    non_ascii_byte_ids,
    protected_ids,
    slice_weights,
    write_student,
)
from safetensors import safe_open

from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash


def retained_ffn_rows(wide, narrow):
    def signatures(matrix):
        return matrix[:, :32].contiguous().view(torch.uint8).numpy()

    table = {row.tobytes(): index for index, row in enumerate(signatures(wide))}
    if len(table) != wide.shape[0]:
        raise ValueError("Cannot uniquely identify the original FFN rows")
    return torch.tensor([table[row.tobytes()] for row in signatures(narrow)], dtype=torch.long)


def verify_body_transition(original, full, layers, d_model):
    """Check actual parameters along the frozen body's exact FFN subset."""
    ffn_names = {f"model.layers.{layer}.mlp.{kind}_proj.weight"
                 for layer in range(layers) for kind in ("gate", "up", "down")}
    restored = []
    with safe_open(original / "model.safetensors", framework="pt") as prior:
        if set(prior.keys()) != full.keys():
            raise ValueError("The original and restored body tensor names differ")
        for key in full.keys() - ffn_names:
            old = prior.get_tensor(key)
            if old.dtype != full[key].dtype or old.shape != full[key].shape or not torch.equal(
                old.view(torch.uint8), full[key].view(torch.uint8)
            ):
                raise ValueError(f"The pure Q/K body changed the non-FFN tensor {key}")
        for layer in range(layers):
            prefix = f"model.layers.{layer}.mlp."
            old_gate = prior.get_tensor(prefix + "gate_proj.weight")
            gate = full[prefix + "gate_proj.weight"]
            keep = retained_ffn_rows(gate, old_gate)
            restored.append(gate.shape[0] - keep.numel())
            if keep.unique().numel() != keep.numel():
                raise ValueError(f"Existing FFN channels do not map uniquely at layer {layer}")
            for kind, axis in (("gate", 0), ("up", 0), ("down", 1)):
                key = prefix + kind + "_proj.weight"
                previous = prior.get_tensor(key)
                expected = full[key].index_select(axis, keep)
                if (previous.dtype != expected.dtype or previous.shape != expected.shape
                        or not torch.equal(previous.view(torch.uint8), expected.view(torch.uint8))):
                    raise ValueError(f"The original FFN weights do not match the exact restored subset: {key}")
    return {"restored_channels_by_layer": restored, "restored_ffn_channels": sum(restored),
            "restored_ffn_parameters": 3 * d_model * sum(restored),
            "unchanged_non_ffn_tensors": len(full) - len(ffn_names), "exact_ffn_subset_tensors": len(ffn_names)}


@torch.inference_mode()
def export(plan_path, device):
    trial = source_plan(plan_path)
    original_plan = Path(trial["ranking_registration"])
    original = source_plan(original_plan)
    source, body, output = (Path(trial[key]) for key in ("ranking_teacher", "teacher", "output"))
    if output.exists():
        raise ValueError("The only registered candidate already exists")
    prior_mapping = json.loads((Path(trial["ranking_parent"]) / "mapping.json").read_text())
    if (prior_mapping["plan_sha256"], prior_mapping["model_sha256"]) != (
        file_hash(original_plan), trial["ranking_parent_model_sha256"]
    ):
        raise ValueError("The old 16,384 contextual order is no longer the registered parent")
    original_order = prior_mapping["removed_teacher_ids"]
    if (source != Path(original["teacher"]) or len(original_order) != original["removed"]
            or file_hash(source / "model.safetensors") != original["anchor_weights_sha256"]
            or file_hash(body / "model.safetensors") != trial["anchor_weights_sha256"]):
        raise ValueError("The frozen ranking teacher or the pure-Q/K body changed")
    started = time.perf_counter()
    config, generation, graph, tokenizer_config = (
        json.loads((body / name).read_text()) for name in
        ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")
    )
    source_config = json.loads((source / "config.json").read_text())
    widths = source_config.pop("intermediate_sizes")
    if source_config != config or len(widths) != config["num_hidden_layers"]:
        raise ValueError("The body should restore only FFN widths under unchanged Q/K and RoPE settings")
    if file_hash(body / "tokenizer.json") != file_hash(source / "tokenizer.json"):
        raise ValueError("The restored body changed the original BPE graph")
    ranks, dependencies = merge_index(graph["model"])
    protected = non_ascii_byte_ids(graph) | protected_ids(graph, tokenizer_config, source_config, generation)
    ascii45 = json.loads((Path(original["ascii45_control"]) / "mapping.json").read_text())
    baseline = set(ascii45["removed_teacher_ids"])
    sequences, receipts = calibration_inputs(source / "tokenizer.json", original["calibration"])

    torch.set_float32_matmul_precision("high")
    model = load_checkpoint(source, device)
    analytical = normalized_log_mass(expected_logit_mass(model, original))
    cap = max(analytical[index] for index in baseline) + math.log(original["maximum_analytic_mass_ratio"])
    eligible = {index for index, rank in ranks.items()
                if rank >= original["first_rank"] and index not in protected and analytical[index] <= cap}
    ids = sorted(eligible)
    split = forced_splits(graph, dependencies, baseline, eligible)
    first, split_length = zip(*(split[index] for index in ids), strict=True)
    extra = [length - 1 for length in split_length]
    contextual, entropy, chunks = context_risk(
        model, sequences, ids, first, extra, original["calibration"]["head_chunk"], device
    )
    del model
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    analytical_tensor = torch.tensor(analytical, dtype=torch.float64)
    expected = deletion_risk(analytical_tensor[ids], analytical_tensor[list(first)], torch.tensor(extra),
                             -(analytical_tensor.exp() * analytical_tensor).sum())
    ranking = (contextual[0] + contextual[1]) * (expected[0] + expected[1])
    ordered = [ids[i] for i in ranking.argsort(stable=True).tolist()]
    if ordered[:len(original_order)] != original_order:
        first_error = next(i for i, (a, b) in enumerate(zip(ordered, original_order)) if a != b)
        raise ValueError(f"The contextual order did not reproduce the old prefix at position {first_error}")
    count = trial["removed"]
    removed = ordered[:count]
    added = removed[len(original_order):]
    if len(removed) != count or len(added) != trial["additional_ascii_rows"] or set(removed) & protected:
        raise ValueError("The exact ordered extension violates the ASCII or physical budget")
    keep = sorted(set(range(config["vocab_size"])) - set(removed))

    state = read_weights(body)
    audit = verify_body_transition(source, state, config["num_hidden_layers"], config["hidden_size"])
    delta = len(added) * len(VOCAB_TENSORS) * config["hidden_size"]
    if (audit["restored_ffn_channels"], audit["restored_ffn_parameters"], delta) != (
        trial["restored_ffn_channels"], trial["restored_ffn_parameters"], trial["restored_ffn_parameters"]
    ):
        raise ValueError("The exact FFN and vocabulary exchange does not preserve the total budget")
    sliced, starting_parameters = slice_weights(state, config, keep, trial["expected_student_parameters"])
    record = {
        "arm": "context_rebalanced", "plan_sha256": file_hash(plan_path),
        "anchor_weights_sha256": trial["anchor_weights_sha256"], "ranking_parent_sha256": prior_mapping["model_sha256"],
        "ranking_teacher_sha256": original["anchor_weights_sha256"],
        "original_parameters": starting_parameters, "parameters": trial["expected_student_parameters"],
        "calibration_tokens": sum(map(len, sequences)), "new_calibration_tokens": 0, "forward_passes": 1,
        "backward_steps": 0, "removed_rules": 0,
        "replayed_training_input": receipts, "replay_head_chunks": chunks, "replayed_teacher_entropy_nats": entropy,
        "exact_ranking_prefix": len(original_order), "additional_ascii_rows": len(added),
        "non_ascii_retained": len(non_ascii_byte_ids(graph)),
        "audited_body_restore": audit,
        "masked_probability_diagnostics": {
            "old": mask_statistics(graph, dependencies, set(original_order), analytical),
            "new": mask_statistics(graph, dependencies, set(removed), analytical),
        },
    }
    fingerprint = write_student(sliced, body, output, config, generation, keep, removed, record, started)
    print(output, trial["expected_student_parameters"], fingerprint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:2",), default="cuda:2")
    args = parser.parse_args()
    export(args.plan, args.device)
