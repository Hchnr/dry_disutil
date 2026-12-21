"""Allocate an ASCII BPE budget using conditional first-piece deletion risk."""

import argparse
import gc
import hashlib
import json
import math
import time
from itertools import islice
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import expected_logit_mass, source_plan
from prepare_olmo_bpe_semantic_guard import mask_statistics, normalized_log_mass
from prepare_olmo_bpe_visibility import (
    merge_index,
    non_ascii_byte_ids,
    protected_ids,
    slice_weights,
    write_student,
)
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import read_jsonl
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash


def calibration_inputs(graph, calibration):
    expected = calibration["documents"]
    corpus = Path(calibration["path"])
    tokenizer = Tokenizer.from_file(str(graph))
    selected = list(islice(read_jsonl(corpus), len(expected)))
    if [row["id"] for row in selected] != [row["id"] for row in expected]:
        raise ValueError("The fixed training documents changed")
    length = calibration["tokens_per_document"]
    sequences, receipts = [], []
    for row, spec in zip(selected, expected, strict=True):
        digest = hashlib.sha256(row["text"].encode("utf8")).hexdigest()
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids[:length]
        token_hash = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        if digest != spec["text_sha256"] or len(tokens) != length or token_hash != spec["input_ids_sha256"]:
            raise ValueError(f"The registered training prefix changed: {row['id']}")
        sequences.append(tokens)
        receipts.append({"id": row["id"], "text_sha256": digest, "input_ids_sha256": token_hash, "tokens": length})
    return sequences, receipts


def forced_splits(graph, dependencies, baseline, eligible):
    visible = sorted(set(graph["model"]["vocab"].values()) - baseline)
    tokenizer = VisibleBPE(graph, visible)
    expansions = tokenizer._expansions
    first_and_length = {}
    for left, right, output in dependencies:
        if output not in eligible:
            continue
        length = len(expansions[left]) + len(expansions[right])
        if output not in first_and_length or length < first_and_length[output][1]:
            first_and_length[output] = visible[expansions[left][0]], length
    if first_and_length.keys() != eligible:
        raise ValueError("An eligible token lacks the original graph decomposition")
    return first_and_length


def deletion_risk(log_token, log_first, extra, entropy):
    """Single-row KL after mapping its probability to the surviving first piece."""
    probability, first = log_token.exp(), log_first.exp()
    if torch.any(probability >= 1):
        raise ValueError("Single-row renormalization requires nonzero retained probability")
    first_kl = ((probability + first) * torch.nn.functional.softplus(log_token - log_first)
                + torch.log1p(-probability)).clamp_min(0)
    follow_cost = extra * probability * entropy
    return first_kl, follow_cost


def context_risk(model, sequences, candidates, first_tokens, extra, chunk, device):
    tokens = torch.tensor(sequences, dtype=torch.long, device=device)
    with olmo_layer_rope(model):
        hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state.flatten(0, 1)
    candidates = torch.tensor(candidates, device=device)
    first_tokens = torch.tensor(first_tokens, device=device)
    extra = torch.tensor(extra, dtype=torch.float64, device=device)
    sums = torch.zeros((3, len(candidates)), dtype=torch.float64, device=device)
    entropy_sum = 0.
    calls = 0
    for states in hidden.split(chunk):
        log_probability = model.lm_head(states).log_softmax(dim=-1, dtype=torch.float32)
        entropy = -(log_probability.exp() * log_probability).sum(dim=-1, dtype=torch.float64)
        log_i = log_probability.index_select(1, candidates).double()
        log_first = log_probability.index_select(1, first_tokens).double()
        first_kl, follow_cost = deletion_risk(log_i, log_first, extra, entropy[:, None])
        sums += torch.stack((first_kl.sum(0), follow_cost.sum(0), log_i.exp().sum(0)))
        entropy_sum += entropy.sum().item()
        calls += 1
    if not torch.isfinite(sums).all().item():
        raise ValueError("Nonfinite contextual deletion risk")
    return sums.cpu() / tokens.numel(), entropy_sum / tokens.numel(), calls


@torch.inference_mode()
def export(plan_path, device):
    spec = source_plan(plan_path)
    source, target, control = (Path(spec[name]) for name in ("teacher", "output", "ascii45_control"))
    if target.exists():
        raise ValueError("Use a new registered checkpoint directory")
    anchor_sha = file_hash(source / "model.safetensors")
    if anchor_sha != spec["anchor_weights_sha256"]:
        raise ValueError("The 5.098% anchor changed")
    prior = json.loads((control / "mapping.json").read_text())
    baseline = set(prior["removed_teacher_ids"])
    if (len(baseline) != spec["removed"] or prior["parameters"] != spec["expected_student_parameters"]
            or prior["anchor_weights_sha256"] != anchor_sha
            or prior["tokenizer_sha256"] != file_hash(source / "tokenizer.json")):
        raise ValueError("The 45k ASCII comparator does not match the same-budget plan")

    start = time.perf_counter()
    config, generation, graph, tokenizer_config = (
        json.loads((source / filename).read_text()) for filename in
        ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")
    )
    vocab_size = len(graph["model"]["vocab"])
    if vocab_size != spec["graph_vocab_size"] or vocab_size != config["vocab_size"]:
        raise ValueError("Unexpected shared BPE graph vocabulary size")
    ranks, dependencies = merge_index(graph["model"])
    non_ascii = non_ascii_byte_ids(graph)
    controls = protected_ids(graph, tokenizer_config, config, generation)
    protected = non_ascii | controls
    all_eligible = {index for index, rank in ranks.items() if rank >= spec["first_rank"] and index not in protected}
    if not baseline <= all_eligible:
        raise ValueError("A comparator row falls outside the same registered ASCII pool")
    sequences, receipts = calibration_inputs(source / "tokenizer.json", spec["calibration"])
    tokens = sum(map(len, sequences))
    if tokens != spec["calibration"]["total_tokens"]:
        raise ValueError("The teacher received a different number of calibrated token positions")

    torch.set_float32_matmul_precision("high")
    model = load_checkpoint(source, device)
    began = time.perf_counter()
    analytic_log_mass = normalized_log_mass(expected_logit_mass(model, spec))
    analytic_seconds = time.perf_counter() - began
    cap = max(analytic_log_mass[index] for index in baseline) + math.log(spec["maximum_analytic_mass_ratio"])
    eligible = {index for index in all_eligible if analytic_log_mass[index] <= cap}
    halves = forced_splits(graph, dependencies, baseline, eligible)
    ids = sorted(eligible)
    first_ids, lengths = zip(*(halves[index] for index in ids), strict=True)
    extra = [length - 1 for length in lengths]
    began = time.perf_counter()
    observed, mean_entropy, head_chunks = context_risk(
        model, sequences, ids, first_ids, extra, spec["calibration"]["head_chunk"], device
    )
    calibrated_seconds = time.perf_counter() - began
    del model
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()

    analytic = torch.tensor(analytic_log_mass, dtype=torch.float64)
    analytic_entropy = -(analytic.exp() * analytic).sum()
    predicted = deletion_risk(analytic[ids], analytic[list(first_ids)], torch.tensor(extra), analytic_entropy)
    costs = (observed[0] + observed[1]) * (predicted[0] + predicted[1])
    order = costs.argsort(stable=True)[:spec["removed"]].tolist()
    removed = [ids[i] for i in order]
    hidden = set(removed)
    if len(hidden) != spec["removed"] or hidden & protected:
        raise ValueError("The exported visibility set violates the frozen budget")
    keeps = sorted(set(range(vocab_size)) - hidden)
    weights, original = slice_weights(read_weights(source), config, keeps, spec["expected_student_parameters"])
    prior_rows = [i for i, index in enumerate(ids) if index in baseline]
    proxy = {arm: mask_statistics(graph, dependencies, selected, analytic_log_mass)
             for arm, selected in (("candidate", hidden), ("ascii45", baseline))}
    record = {
        "arm": "context_risk", "plan_sha256": file_hash(plan_path), "anchor_weights_sha256": anchor_sha,
        "original_parameters": original, "parameters": spec["expected_student_parameters"], "removed_rules": 0,
        "calibration_tokens": tokens, "forward_passes": 1, "backward_steps": 0,
        "calibration": {"documents": receipts, "head_chunks": head_chunks, "mean_teacher_entropy_nats": mean_entropy,
                        "source": spec["calibration"]["path"], "head_calibration_seconds": calibrated_seconds},
        "mass_estimation_seconds": analytic_seconds,
        "eligibility": {"non_ascii_retained": len(non_ascii), "control_ids_retained": len(controls),
                        "eligible_before_mass_guard": len(all_eligible), "eligible_within_mass_guard": len(eligible),
                        "maximum_analytic_mass_ratio": spec["maximum_analytic_mass_ratio"]},
        "comparison": {"shared_removed_ids": len(hidden & baseline), "candidate_only_removed_ids": len(hidden - baseline),
                       "ascii45_only_removed_ids": len(baseline - hidden),
                       "analytic_final_mask_diagnostics": proxy,
                       "independent_row_contextual_candidate": observed[:, order].sum(1).tolist(),
                       "independent_row_contextual_ascii45": observed[:, prior_rows].sum(1).tolist(),
                       "contextual_row_metric_order": ["first_piece_kl_nats", "future_piece_entropy_nats", "probability_mass"]},
    }
    fingerprint = write_student(weights, source, target, config, generation, keeps, removed, record, start)
    print(target, spec["expected_student_parameters"], fingerprint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    export(args.plan, args.device)
