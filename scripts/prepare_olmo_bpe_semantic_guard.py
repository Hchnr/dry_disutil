"""Allocate an ASCII-only visibility budget by lexical coverage and split cost."""

import argparse
import gc
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import expected_logit_mass, source_plan
from prepare_olmo_bpe_visibility import (
    merge_index,
    non_ascii_byte_ids,
    protected_ids,
    slice_weights,
    write_student,
)

from drydistill.bpe_visibility import VisibleBPE
from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash


def lexical_guard(graph, ranks, max_short_bytes):
    """Protect short ASCII pieces and one early merge in each nontrivial lexical family."""
    literal = {chr(byte): byte for byte in range(33, 127)}
    escaped = {chr(256 + i): byte for i, byte in enumerate([*range(33), 127])}
    char_to_byte = {**literal, **escaped}
    vocab = graph["model"]["vocab"]
    non_ascii = non_ascii_byte_ids(graph)
    decoded = {index: bytes(char_to_byte[c] for c in surface) for surface, index in vocab.items()
               if index not in non_ascii}
    short = {index for index, value in decoded.items() if len(value.removeprefix(b" ")) <= max_short_bytes}
    groups = defaultdict(list)
    for index, value in decoded.items():
        spelling = value.removeprefix(b" ")
        if re.fullmatch(rb"[A-Za-z]+", spelling):
            groups[spelling.lower()].append(index)
    families = [ids for ids in groups.values() if len(ids) > 1]
    heads = {min(ids, key=lambda index: (ranks.get(index, -1), index)) for ids in families}
    return non_ascii, short, heads, len(families)


def normalized_log_mass(scores):
    peak = max(scores)
    log_normalizer = peak + math.log(math.fsum(math.exp(value - peak) for value in scores))
    return [value - log_normalizer for value in scores]


def best_split_costs(graph, dependencies, frozen_visible, eligible, log_mass):
    """Find the deployed shortest expansion of each candidate with that piece hidden."""
    tokenizer = VisibleBPE(graph, frozen_visible)
    # The deployed encoder stores shortest expansions as visible model IDs.
    expanded_costs = [math.fsum(log_mass[frozen_visible[index]] for index in expansion)
                      for expansion in tokenizer._expansions]
    lengths = [len(expansion) for expansion in tokenizer._expansions]
    best = {}
    for left, right, output in dependencies:
        if output not in eligible:
            continue
        pieces = lengths[left] + lengths[right]
        if output not in best or pieces < best[output][0]:
            best[output] = pieces, expanded_costs[left] + expanded_costs[right]
    if best.keys() != eligible:
        raise ValueError("A candidate lacks a shortest graph expansion")
    return best


def incremental_cost(log_probability, split_log_probability):
    gap = log_probability - split_log_probability
    return math.exp(log_probability) * (max(gap, 0.) + math.log1p(math.exp(-abs(gap))))


def select(graph, ranked, dependencies, baseline, protected, first_rank, count, log_mass):
    eligible = {index for index, rank in ranked.items() if rank >= first_rank and index not in protected}
    if not 0 < count <= len(eligible):
        raise ValueError("Not enough eligible visibility rows at the registered budget")
    # Restore rows that are hard-protected before pricing splits under the old mask.
    frozen_visible = sorted(set(range(len(log_mass))) - (baseline - protected))
    split = best_split_costs(graph, dependencies, frozen_visible, eligible, log_mass)
    cost = {index: incremental_cost(log_mass[index], value) for index, (_, value) in split.items()}
    return sorted(eligible, key=lambda index: (cost[index], index))[:count], eligible


def mask_statistics(graph, dependencies, hidden, log_mass):
    all_ids = set(range(len(log_mass)))
    visible = sorted(all_ids - hidden)
    split = best_split_costs(graph, dependencies, visible, hidden, log_mass)
    probability = math.fsum(math.exp(log_mass[index]) for index in hidden)
    return {
        "removed_mass_proxy": probability,
        "cost_proxy_nats_per_original_token": math.fsum(
            incremental_cost(log_mass[index], value) for index, (_, value) in split.items()
        ),
        "mean_split_pieces_weighted_by_hidden_mass": math.fsum(
            math.exp(log_mass[index]) * pieces for index, (pieces, _) in split.items()
        ) / probability,
        "hidden_outputs_used_by_visible_merges": len({index for left, right, out in dependencies
                                                     for index in (left, right) if out not in hidden and index in hidden}),
    }


@torch.inference_mode()
def export(plan_path, device):
    plan = source_plan(plan_path)
    source, target, control = (Path(plan[key]) for key in ("teacher", "output", "ascii45_control"))
    if target.exists():
        raise ValueError("Use a new output directory")
    anchor = file_hash(source / "model.safetensors")
    if anchor != plan["anchor_weights_sha256"]:
        raise ValueError("The 5.098% anchor changed")
    prior = json.loads((control / "mapping.json").read_text())
    baseline = set(prior["removed_teacher_ids"])
    if (len(baseline) != plan["removed"] or prior["parameters"] != plan["expected_student_parameters"]
            or prior["anchor_weights_sha256"] != anchor
            or prior["tokenizer_sha256"] != file_hash(source / "tokenizer.json")):
        raise ValueError("The prior 45k mask did not use the same vocabulary budget and anchor")

    start = time.perf_counter()
    config, generation, graph, tokenizer_config = (
        json.loads((source / filename).read_text()) for filename in
        ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")
    )
    ranks, dependencies = merge_index(graph["model"])
    vocab_size = len(graph["model"]["vocab"])
    if vocab_size != config["vocab_size"] or vocab_size != plan["graph_vocab_size"]:
        raise ValueError("Mismatch between registered graph, vocabulary and weights")
    controls = protected_ids(graph, tokenizer_config, config, generation)
    non_ascii, short, class_heads, num_families = lexical_guard(graph, ranks, plan["max_short_ascii_bytes"])
    protected = controls | non_ascii | short | class_heads
    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(source, device)
    began = time.perf_counter()
    mass = normalized_log_mass(expected_logit_mass(net, plan))
    mass_seconds = time.perf_counter() - began
    del net
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    ranked, eligible = select(graph, ranks, dependencies, baseline, protected, plan["first_rank"], plan["removed"], mass)
    hidden = set(ranked)
    keep = sorted(set(range(vocab_size)) - hidden)
    if hidden & protected or len(hidden) != plan["removed"]:
        raise ValueError("The physical visibility set violates a registered protection or removal budget")
    weights, original = slice_weights(read_weights(source), config, keep, plan["expected_student_parameters"])
    record = {
        "arm": "semantic_guard", "plan_sha256": file_hash(plan_path), "anchor_weights_sha256": anchor,
        "parameters": plan["expected_student_parameters"], "original_parameters": original,
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0, "removed_rules": 0,
        "mass_estimation_seconds": mass_seconds,
        "lexical_guard": {
            "non_ascii_retained": len(non_ascii), "control_ids_retained": len(controls),
            "short_ascii_retained": len(short), "word_families_with_multiple_variants": num_families,
            "word_family_heads_retained": len(class_heads),
            "old_hidden_short_ascii_restored": len(baseline & short),
            "old_hidden_family_heads_restored": len(baseline & class_heads),
            "old_hidden_union_restored_by_guard": len(baseline & (short | class_heads)),
            "eligible_vocabulary": len(eligible),
        },
        "comparison": {
            "shared_removed_ids": len(hidden & baseline),
            "candidate_only_removed_ids": len(hidden - baseline),
            "ascii45_only_removed_ids": len(baseline - hidden),
            "candidate": mask_statistics(graph, dependencies, hidden, mass),
            "ascii45": mask_statistics(graph, dependencies, baseline, mass),
        },
    }
    fingerprint = write_student(weights, source, target, config, generation, keep, ranked, record, start)
    print(target, plan["expected_student_parameters"], fingerprint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    export(args.plan, args.device)
