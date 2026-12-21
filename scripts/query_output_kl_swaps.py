"""Use end-to-end teacher KL to exchange RoPE planes at a fixed physical row budget."""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_body_fisher import RANK, export, load_masks, token_record
from query_pair_reference import PAIR_FLOOR, select_planes
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump


@contextmanager
def projection_gates(model, base, gates, *, mask_keys=False):
    # One query gate scales the whole plane's dot product. Also masking the key is
    # only needed to verify equivalence with simultaneous binary masks.
    base = base.to(model.device)
    by_layer = gates.transpose(0, 1) if gates.ndim == 4 else gates[:, None]

    def multiply(layer, projection):
        keep = (~base[layer, projection]).flatten(-2)

        def apply(_module, _args, output):
            if projection == 0 or mask_keys:
                scale = torch.cat((by_layer[layer], by_layer[layer]), dim=-1) * keep
                scale = scale.flatten(1).unsqueeze(1)
            else:
                scale = keep.flatten()
            return (output.float() * scale).to(output.dtype)

        return apply

    handles = []
    for layer, block in enumerate(model.model.layers):
        for projection, role in enumerate(("q", "k")):
            norm = getattr(block.self_attn, f"{role}_norm")
            handles.append(norm.register_forward_hook(multiply(layer, projection)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def exchanges(start, base, priority, gradient, limits, band=4096, bound_priority=False):
    """Pair planes of identical row cost and preserve each head's capacity floor."""
    costs = (~base).sum(dim=(1, 3))
    active = (~base).any(dim=3).all(dim=1)
    head_remaining = (active & ~start).sum(dim=-1).flatten().tolist()
    active = active.flatten().tolist()
    width = start.shape[-1]
    original = start.flatten()
    scores = priority.flatten() / costs.flatten().clamp_min(1)
    bins = scores.clamp_min(torch.finfo(scores.dtype).tiny).log2().floor() if bound_priority else torch.zeros_like(scores)
    gradient = gradient.flatten()
    possible = []
    for cost in range(1, 5):
        selected = torch.where(original & (costs.flatten() == cost))[0]
        available = torch.where(~original & (costs.flatten() == cost))[0]
        selected = selected[scores[selected].argsort(descending=True, stable=True)[:band]]
        available = available[scores[available].argsort(stable=True)[:band]]
        for group in bins[selected].unique():
            restores = selected[bins[selected] == group]
            removals = available[bins[available] == group]
            count = min(len(restores), len(removals))
            restores = restores[gradient[restores].argsort(stable=True)[:count]]
            removals = removals[gradient[removals].argsort(descending=True, stable=True)[:count]]
            improvements = gradient[removals] - gradient[restores]
            possible.extend(zip(improvements.tolist(), restores.tolist(), removals.tolist(), strict=True))
    moves = []
    keep = original.clone()
    snapshots = {}
    for improvement, restore, remove in sorted(possible, reverse=True):
        if improvement <= 0:
            break
        left, right = restore // width, remove // width
        if active[remove] and head_remaining[right] + int(left == right and active[restore]) <= PAIR_FLOOR:
            continue
        keep[restore], keep[remove] = False, True
        head_remaining[left] += int(active[restore])
        head_remaining[right] -= int(active[remove])
        moves.append((restore, remove, improvement))
        count = len(moves)
        if count in limits:
            snapshots[count] = keep.view_as(start).clone()
        if count == limits[-1]:
            break
    return snapshots, moves


def divergences(model, inputs, reference, base, gates, mask_keys=False):
    with projection_gates(model, base, gates, mask_keys=mask_keys):
        output = model(inputs, use_cache=False, logits_to_keep=len(reference)).logits[0].float()
    actual = output.log_softmax(dim=-1)
    return (reference.exp() * (reference - actual)).sum(dim=-1), output.detach()


def measures(values):
    return {"mean_kl": float(values.mean()), "worst_quartile_kl": float(values.topk(len(values) // 4).values.mean())}


def run(args):
    reference = json.loads((args.anchor / "mapping.json").read_text())
    cross = json.loads((args.reference / "config.json").read_text())
    source = json.loads((args.teacher / "config.json").read_text())
    if (source["model_type"], source["num_attention_heads"], source["num_key_value_heads"]) != ("olmo3", 32, 32):
        raise ValueError("This matched-budget study expects standard OLMo 3 7B attention")
    if reference["variant"] != "tailrankfisher512" or reference["score_sha256"] != sha256(args.anchor_scores):
        raise ValueError("Unexpected anchor checkpoint or priority cache")
    if reference["frozen_cross6_mapping_sha256"] != sha256(args.reference / "mapping.json"):
        raise ValueError("The anchor and the comparison reference were exported against different baselines")
    args.net_rows, args.seed = reference["net_qk_rows"], reference["seed"]
    base = load_file(args.gain_scores)["base"]
    priority = load_file(args.anchor_scores)["tailrankfisher512"]
    dense = load_masks(json.loads((args.anchor / "config.json").read_text()), base)
    reconstructed, chosen = select_planes(priority, base, args.net_rows, RANK)
    if not torch.equal(dense, reconstructed):
        raise ValueError("Could not reconstruct the actual anchor mask")
    tokenizer = Tokenizer.from_file(str(args.teacher / "tokenizer.json"))
    ids, provenance = token_record(tokenizer, args.calibration, 512)
    if provenance["token_ids_sha256"]["512"] != reference["calibration"]["docs"][0]["sha256"]:
        raise ValueError("The exchange scores must reuse the original 512 input tokens")
    if args.output.exists():
        raise ValueError("Use a new output path to preserve previous candidates")
    args.output.mkdir(parents=True)
    model = load_checkpoint(args.teacher, args.device).requires_grad_(False)
    ids = torch.tensor([ids], device=args.device)
    binary = (~chosen).to(device=args.device, dtype=torch.float32)
    gates = binary.detach().clone().requires_grad_(True)
    candidates = {}
    record = {}
    gradients = {}
    begin = time.monotonic()
    with olmo_layer_rope(model):
        with torch.no_grad():
            target = model(ids, use_cache=False, logits_to_keep=128).logits[0].float().log_softmax(-1)
            check, check_logits = divergences(model, ids, target, base, binary, mask_keys=True)
        loss, logits = divergences(model, ids, target, base, gates)
        maximum_difference = float((logits - check_logits).abs().max())
        if maximum_difference > 0.03125 or abs(float(loss.detach().mean() - check.mean())) > 5e-4:
            raise ValueError(f"Query-only gate and two-sided dense mask diverge by {maximum_difference}")
        record["anchor"] = {**measures(check), "max_logit_difference_against_two_sided_mask": maximum_difference}
        means = loss.mean()
        upper = loss.topk(len(loss) // 4).values.mean()
        gradients["mean"] = torch.autograd.grad(means, gates, retain_graph=True)[0].detach().cpu()
        gradients["risk"] = torch.autograd.grad((means + upper) / 2, gates)[0].detach().cpu()
        del means, upper, loss, logits, check_logits, gates
        for kind, gradient in gradients.items():
            snapshots, moves = exchanges(chosen, base, priority, gradient, args.swaps)
            if not snapshots:
                raise RuntimeError(f"No feasible positive-predicted swaps for {kind}")
            best = None
            with torch.no_grad():
                for count, snapshot in snapshots.items():
                    values, _ = divergences(model, ids, target, base, (~snapshot).to(args.device).float())
                    fit = measures(values)
                    key = fit["mean_kl"] if kind == "mean" else (fit["mean_kl"] + fit["worst_quartile_kl"]) / 2
                    record[f"{kind}_{count}"] = {**fit, "linear_kl_reduction": sum(item[2] for item in moves[:count])}
                    if best is None or key < best[0]:
                        best = key, count, snapshot
            _, count, snapshot = best
            mask, observed = select_planes((~snapshot).float(), base, args.net_rows, RANK)
            if not torch.equal(snapshot, observed) or int(mask.sum()) != int(dense.sum()):
                raise ValueError("Exact export would change the proposed Q/K budget or swaps")
            name = f"swap{kind}512"
            candidates[name] = (~snapshot).float()
            record[name] = {"exchange_pairs": count, "trial_forwards": len(snapshots)}
    provenance.update({"scored_queries": 128, "ranking_band_per_plane_cost": 4096, "line_search_swaps": args.swaps,
                       "prior_teacher_forward_passes": 1, "new_unmasked_teacher_forward_passes": 1,
                       "new_masked_forward_passes": 2 + sum(record[alias]["trial_forwards"] for alias in candidates),
                       "end_to_end_seconds": time.monotonic() - begin, "anchor_model_sha256": reference["model_sha256"],
                       "trials": record})
    print("CALIBRATION", json.dumps(record), flush=True)
    save_file({**candidates, **gradients, "base": base, "anchor": chosen}, args.output / "plane_scores.safetensors")
    dump(args.output / "calibration.json", provenance)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    del model
    torch.cuda.empty_cache()
    cross_mask = load_masks(cross, base)
    for name, score in candidates.items():
        usage = {"forward_passes": 2 + provenance["new_masked_forward_passes"],
                 "backward_steps": 2, "calibration_tokens": 512}
        export(args, name, score, source, state, base, cross_mask, provenance, usage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--anchor-scores", type=Path, required=True)
    parser.add_argument("--gain-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--swaps", type=int, nargs="+", default=(128, 384, 1024))
    args = parser.parse_args()
    if sorted(set(args.swaps)) != list(args.swaps) or min(args.swaps) <= 0:
        parser.error("--swaps must be unique ascending positive values")
    run(args)
