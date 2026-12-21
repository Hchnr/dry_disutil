"""Allocate a fixed number of RMS repair rows without moving any retained Q/K coordinate."""

import argparse
import json
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_body_fisher import token_record
from query_calibration_diversity import digest
from query_layered_frontier import write_student
from safetensors.torch import load_file, safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import PROJECTION_CONFIGS
from drydistill.single_probe import dump


def repair_rows(dropped, frozen, ranks, seed):
    """Keep the frozen PCA prefix and extend it inside its orthogonal complement."""
    dtype = frozen.dtype
    dropped = dropped.float()
    frozen_pca = frozen[:-1]
    extra = max(ranks) - len(frozen)
    basis = torch.linalg.qr(frozen_pca.float().T).Q
    residual = dropped - (dropped @ basis) @ basis.T
    with torch.random.fork_rng(devices=[dropped.device.index] if dropped.is_cuda else []):
        torch.manual_seed(seed)
        _, singular, right = torch.pca_lowrank(residual, q=extra + 8, center=False, niter=3)
    directions = torch.cat((frozen_pca, (singular[:extra, None] * right[:, :extra].T).to(dtype)))
    energy = dropped.square().sum(0)
    rows = []
    for rank in ranks:
        if rank == len(frozen):
            rows.append(frozen)
        else:
            prefix = directions[:rank - 1]
            diagonal = (energy - prefix.float().square().sum(0)).clamp_min(0).sqrt()[None]
            rows.append(torch.cat((prefix, diagonal.to(dtype))))
    return rows


def rms_scale_errors(hidden, raw, keep, repairs, epsilon):
    """Estimate the change to a retained coordinate's RMS multiplier."""
    base = raw.float().square().sum(-1) + raw.shape[-1] * epsilon
    kept = raw[:, keep].float().square().sum(-1) + raw.shape[-1] * epsilon
    hidden_squared = hidden.float().square()
    errors = []
    for rows in repairs:
        energy = hidden_squared @ rows[-1].float().square()
        if len(rows) > 1:
            energy += F.linear(hidden, rows[:-1]).float().square().sum(-1)
        energy = energy.sqrt().to(raw.dtype).float().square()
        errors.append((base / (kept + energy)).sqrt() - 1)
    return torch.stack(errors, dim=1)


def fisher_cost(query, key, q_error, k_error, scaling, window, *, chunk=128):
    """Evaluate all pairs of rank costs using their centered attention score derivatives."""
    length, rank_count = q_error.shape
    positions = torch.arange(length, device=query.device)
    result = query.new_zeros((rank_count, rank_count), dtype=torch.float64)
    k_squared = k_error.square()
    for index in positions[1:].split(chunk):
        visible = positions[None] <= index[:, None]
        if window is not None:
            visible &= positions[None] > index[:, None] - window
        scores = (query[:, index] @ key.mT) * scaling
        probabilities = scores.masked_fill(~visible, -torch.inf).softmax(-1)
        first = probabilities * scores
        second = first * scores
        mean = first.sum(-1)
        q_selected = q_error[index]
        q_terms = ((second.sum(-1) - mean.square())[..., None] * q_selected.square()).sum((0, 1))
        k_mean = first @ k_error
        k_terms = ((second @ k_squared) - k_mean.square()).sum((0, 1))
        cross = (second @ k_error) - mean[..., None] * k_mean
        cross_terms = q_selected.T @ cross.sum(0)
        result += (q_terms[:, None] + k_terms[None, :] + 2 * cross_terms).double()
    return result.clamp_min(0) / (query.shape[0] * (length - 1))


def allocate_ranks(costs, ranks, total):
    """Globally minimize the frozen layer costs at exactly the original row budget."""
    states = {0: (0.0, ())}
    for layer_cost in costs.tolist():
        options = {}
        for q, costs_at_q in zip(ranks, layer_cost, strict=True):
            for k, cost in zip(ranks, costs_at_q, strict=True):
                proposal = (cost, (q, k))
                if q + k not in options or proposal < options[q + k]:
                    options[q + k] = proposal
        updated = {}
        for spent, (cost, path) in states.items():
            for rows, (additional, pair) in options.items():
                if spent + rows > total:
                    continue
                proposal = (cost + additional, (*path, pair))
                if spent + rows not in updated or proposal < updated[spent + rows]:
                    updated[spent + rows] = proposal
        states = updated
    if total not in states:
        raise ValueError("No RMS repair allocation preserves the physical parameter count")
    return states[total]


def capture_layer(attention, layer, saved, config, anchor, ranks, candidates, scores, seed):
    def capture(role):
        def read(_module, args, output):
            saved[role] = (args[0][0], output[0])
        return read

    def score(attn, _args, kwargs, _output):
        hidden = kwargs["hidden_states"][0]
        rotations, errors = [], []
        for side, role in enumerate(PROJECTION_CONFIGS):
            name = f"model.layers.{layer}.self_attn.{role}_proj.weight"
            plan = config[PROJECTION_CONFIGS[role]][layer]
            raw, normalized = saved.pop(role)
            keep = torch.tensor(plan["keep"], device=hidden.device)
            removed = torch.ones(raw.shape[-1], device=hidden.device, dtype=torch.bool)
            removed[keep] = False
            native = getattr(attn, f"{role}_proj").weight
            original = anchor.get_slice(name)[len(keep):].to(hidden.device)
            repairs = repair_rows(native[removed], original, ranks, seed + 2 * layer + side)
            candidates[name] = [choice.cpu() for choice in repairs]
            norm = getattr(attn, f"{role}_norm")
            errors.append(rms_scale_errors(hidden, raw, keep, repairs, norm.variance_epsilon))
            normalized = normalized.masked_fill(removed, 0)
            rotations.append(normalized.view(1, len(hidden), attn.config.num_attention_heads, attn.head_dim).transpose(1, 2))
        query, key = apply_rotary_pos_emb(*rotations, *kwargs["position_embeddings"])
        cost = fisher_cost(query[0].float(), key[0].float(), *errors, attn.scaling, attn.sliding_window)
        if not torch.isfinite(cost).all():
            raise ValueError(f"Non-finite rank cost at layer {layer + 1}")
        scores.append(cost.cpu())
        print(f"Layer {layer + 1}: uniform {cost[ranks.index(9), ranks.index(9)].item():.6g}", flush=True)

    return [attention.q_norm.register_forward_hook(capture("q")),
            attention.k_norm.register_forward_hook(capture("k")),
            attention.register_forward_hook(score, with_kwargs=True)]


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    ranks = tuple(plan["rank_choices"])
    receipt = json.loads((args.anchor / "mapping.json").read_text())
    anchor_path = args.anchor / "model.safetensors"
    if receipt["model_sha256"] != plan["anchor_model_sha256"] or sha256(anchor_path) != receipt["model_sha256"]:
        raise ValueError("The frozen anchor differs from the rank allocation plan")
    config = json.loads((args.anchor / "config.json").read_text())
    layers = config["num_hidden_layers"]
    if config["num_attention_heads"] != config["num_key_value_heads"] or any(
        not entry["diagonal"] or entry["rank"] != 9 for key in PROJECTION_CONFIGS.values() for entry in config[key]
    ):
        raise ValueError("Expected an MHA anchor with nine repair rows including a diagonal")
    tokenizer = Tokenizer.from_file(str(args.teacher / "tokenizer.json"))
    ids, calibration = token_record(tokenizer, args.calibration, plan["calibration_tokens"])
    if calibration["dataset_sha256"] != plan["calibration_dataset_sha256"] or digest(ids) != plan["token_ids_sha256"]:
        raise ValueError("The calibration prefix differs from the frozen text")
    args.output.mkdir(parents=True, exist_ok=False)
    teacher = load_checkpoint(args.teacher, args.device)
    candidates, scores = {}, []
    with safe_open(anchor_path, framework="pt", device="cpu") as anchor:
        handles = []
        try:
            with olmo_layer_rope(teacher):
                for i, block in enumerate(teacher.model.layers):
                    handles.extend(capture_layer(block.self_attn, i, {}, config, anchor, ranks, candidates,
                                                 scores, plan["seed"]))
                teacher.model(input_ids=torch.tensor([ids], device=args.device), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
    del teacher
    torch.cuda.empty_cache()
    costs = torch.stack(scores)
    best, allocation = allocate_ranks(costs, ranks, 2 * layers * 9)
    if len(allocation) != layers:
        raise ValueError("Rank costs were not collected for every decoder layer")
    uniform = float(costs[:, ranks.index(9), ranks.index(9)].sum())
    state = load_file(str(anchor_path))
    changed = []
    for layer, pair in enumerate(allocation):
        for role, rank in zip(PROJECTION_CONFIGS, pair, strict=True):
            if rank != 9:
                entry = config[PROJECTION_CONFIGS[role]][layer]
                name = f"model.layers.{layer}.self_attn.{role}_proj.weight"
                entry["rank"] = rank
                state[name] = torch.cat((state[name][:len(entry["keep"])], candidates[name][ranks.index(rank)]))
                changed.append(name)
    parameters = sum(value.numel() for value in state.values())
    if parameters != receipt["parameters"] or not changed:
        raise ValueError("Expected distinct repair rows at the original parameter count")
    model_hash = write_student(state, config, args.teacher, args.output / "student")
    dump(args.output / "student/mapping.json", {
        "plan_sha256": sha256(args.plan), "model_sha256": model_hash, "parameters": parameters,
        "anchor_model_sha256": receipt["model_sha256"], "unchanged_whole_tensors": len(state) - len(changed),
        "rms_ranks_by_layer": allocation, "uniform_fisher_cost": uniform, "adaptive_fisher_cost": best,
        "cost_by_rank_and_layer": costs.tolist(), "changed_tensors": changed,
        "teacher_forward_passes": 1, "gradient_steps": 0, "calibration": calibration,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    run(parser.parse_args())
