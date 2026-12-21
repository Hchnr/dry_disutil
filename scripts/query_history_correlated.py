"""Allocate physical RoPE rows with the directly measured body-Fisher cross-plane terms."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from query_body_fisher import RANK, export, load_masks, token_record
from query_calibration_diversity import collect, digest
from query_history_matched import LONG, TAIL
from query_pair_reference import PAIR_FLOOR, select_planes
from safetensors.torch import load_file, save_file

from drydistill.eval_data import sha256
from drydistill.rope_plane_selection import allocate_quadratic
from drydistill.single_probe import dump, load


def body_gram(query, key, retained_q, retained_k, scale, window, chunk=8, first_query=2):
    """Average categorical Fisher of the per-plane body-logit perturbations."""
    heads, length, width = query.shape
    positions = torch.arange(length, device=query.device)
    pairs = width // 2
    totals = query.new_zeros((heads, pairs, pairs), dtype=torch.float64)
    k0, k1 = retained_k.chunk(2, dim=-1)
    for index in positions[first_query:].split(chunk):
        visible = positions[None] <= index[:, None]
        if window is not None:
            visible &= positions[None] > index[:, None] - window
        body = visible & (positions[None] > 0) & (positions[None] < index[:, None])
        probability = ((query[:, index] @ key.mT) * scale).masked_fill(~visible, -torch.inf).softmax(-1)
        q0, q1 = retained_q[:, index].chunk(2, dim=-1)
        delta = (q0[..., None, :] * k0[:, None] + q1[..., None, :] * k1[:, None]) * scale
        delta *= body[None, :, :, None]
        weighted = (delta * probability.sqrt()[..., None]).reshape(heads, -1, pairs)
        means = (delta * probability[..., None]).sum(dim=-2)
        totals += (weighted.mT @ weighted).double() - (means.mT @ means).double()
    return totals / (length-first_query)


def normalized_gram(gram, priority, correlation_weight=0.5):
    """Keep the original mixed-score diagonal and shrink the empirical correlations."""
    diagonal = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30)
    scales = (priority / diagonal).sqrt()
    result = gram * scales[..., None] * scales[..., None, :] * correlation_weight
    result.diagonal(dim1=-2, dim2=-1).copy_(priority)
    return result


def chosen_score(gram, prior, base, net_rows):
    live = (~base).any(dim=3).all(dim=1)
    costs = (~base).sum(dim=(1, 3)).numpy()
    layers, heads, pairs = live.shape
    budget = net_rows + 2*layers*RANK - int(base.sum())
    shaped = gram.reshape(-1, pairs, pairs).numpy()
    chosen_live = allocate_quadratic(shaped, np.zeros((layers*heads, pairs)), costs.reshape(-1, pairs),
                                     live.reshape(-1, pairs).numpy(), budget, min_live=PAIR_FLOOR)
    chosen = torch.from_numpy(chosen_live).view_as(live)
    score = (~chosen).float()
    _, rebuilt = select_planes(score, base, net_rows, RANK)
    if not torch.equal(chosen, rebuilt):
        raise ValueError("Physical export would not preserve the correlated mask")
    _, anchor = select_planes(prior, base, net_rows, RANK)
    return score, anchor, chosen


@torch.inference_mode()
def run(args):
    reference = json.loads((args.history_reference / "historyfull2048/mapping.json").read_text())
    cache = args.history_reference / "plane_scores.safetensors"
    if sha256(cache) != reference["score_sha256"]:
        raise ValueError("Original long-history scores changed")
    cfg = json.loads((args.teacher / "config.json").read_text())
    if (cfg["model_type"], cfg["num_attention_heads"], cfg["num_key_value_heads"]) != ("olmo3", 32, 32):
        raise ValueError("Expected the OLMo 3 7B MHA teacher")
    args.net_rows, args.seed = reference["net_qk_rows"], reference["seed"]
    frozen = load_file(cache)
    base = load_file(args.prior_scores)["base"]
    args.output.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    ids, provenance = token_record(tokenizer, args.calibration, LONG)
    if digest(ids[-TAIL:]) != reference["calibration"]["query_token_sha256"]:
        raise ValueError("The observed tail differs from the original matched-history comparison")
    inputs = torch.tensor([ids], device=args.device)
    positions = torch.arange(LONG, device=args.device)[None]
    torch.set_float32_matmul_precision("highest")
    start = time.monotonic()
    raw, margin = collect(model, inputs, base, tail_queries=TAIL, position_ids=positions, fisher_score=body_gram)
    gram, fisher = raw[0], frozen["full_fisher"][0]
    error = (gram.diagonal(dim1=-2, dim2=-1) - fisher).norm() / fisher.norm()
    if error > 5e-4:
        raise ValueError(f"Empirical Gram diagonal disagrees with ordinary Fisher by {error}")
    original = frozen["historyfull2048"]
    gram = normalized_gram(gram, original)
    score, anchor, chosen = chosen_score(gram, original, base, args.net_rows)

    def loss(mask):
        weights = mask.to(dtype=gram.dtype)
        return float(torch.einsum("lhp,lhpq,lhq->", weights, gram, weights))

    record = {**provenance, "query_count": TAIL, "query_token_sha256": digest(ids[-TAIL:]),
              "correlation_weight": 0.5, "original_diagonal_priority_sha256": sha256(cache),
              "relative_diagonal_error": float(error), "combined_objective_anchor": loss(anchor),
              "combined_objective_candidate": loss(chosen),
              "anchor_mask_jaccard": float((chosen & anchor).sum() / (chosen | anchor).sum()),
              "analytic_score_seconds": time.monotonic() - start}
    print("SCORED", json.dumps(record), flush=True)
    dump(args.output / "calibration.json", record)
    save_file({"historycorr2048": score, "covariance": raw[0].contiguous(), "margin": margin.contiguous()},
              args.output / "plane_scores.safetensors")
    state = {name: tensor.cpu().contiguous() for name, tensor in model.state_dict().items()}
    del model
    torch.cuda.empty_cache()
    cross = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    export(args, "historycorr2048", score, cfg, state, base, cross, record,
           {"calibration_tokens": LONG, "forward_passes": 2, "reused_forward_passes": 1})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--history-reference", type=Path, required=True)
    parser.add_argument("--prior-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    run(parser.parse_args())
