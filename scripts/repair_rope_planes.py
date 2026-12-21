"""Regenerate a pruned OLMo Q projection with weight-only rotary reconstruction."""

import argparse
import json
from pathlib import Path

import torch
from query_layered_frontier import policy, write_student
from transformers import AutoConfig

from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.rope_repair import PhaseMoments, coefficient_gram, fit_rotation
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def keep_mask(plan, shape, device):
    keep = torch.zeros(shape[0] * shape[1], dtype=torch.bool, device=device)
    keep[plan["keep"]] = True
    return keep.view(shape)


@torch.inference_mode()
def run(args):
    cfg = AutoConfig.from_pretrained(args.teacher, local_files_only=True)
    if cfg.model_type != "olmo3" or cfg.num_attention_heads != cfg.num_key_value_heads or cfg.attention_bias:
        raise ValueError("Use distinct checkpoints for a bias-free OLMo MHA model")
    teacher = read_weights(args.teacher)
    student = read_weights(args.pruned)
    metadata = json.loads((args.pruned / "config.json").read_text())
    masks = [metadata[field] for field in PROJECTION_CONFIGS.values()]
    heads = cfg.num_attention_heads
    shape = (heads, getattr(cfg, "head_dim", None) or cfg.hidden_size // heads)
    layers = len(cfg.layer_types)
    if any(len(mask) != layers for mask in masks):
        raise ValueError("Use a Q/K mask for every layer")
    frequencies = policy(cfg, args.context, args.device)
    moment_by_type = {}
    diagnostics = []
    original_count = sum(t.numel() for t in student.values())
    covariance = None
    if args.embed_prior:
        embedding = teacher["model.embed_tokens.weight"].to(args.device).float()
        covariance = embedding.T @ embedding
        covariance *= args.embed_prior / covariance.diagonal().mean()
        covariance.diagonal().add_(1 - args.embed_prior)

    for layer, kind in enumerate(cfg.layer_types):
        prefix = f"model.layers.{layer}.self_attn."
        qname, kname = (prefix + f"{side}_proj.weight" for side in ("q", "k"))
        qgain, kgain = (teacher[prefix + f"{side}_norm.weight"].to(args.device).view(shape) for side in ("q", "k"))
        q = teacher[qname].to(args.device).reshape(*shape, -1)
        k = teacher[kname].to(args.device).reshape_as(q)
        qplan, kplan = (mask[layer] for mask in masks)
        qkeep, kkeep = (keep_mask(plan, shape, args.device) for plan in (qplan, kplan))
        window = cfg.sliding_window if kind == "sliding_attention" else None
        if kind not in moment_by_type:
            angles, _ = frequencies[layer]
            moment_by_type[kind] = PhaseMoments.causal(angles / min(window or args.context, args.context),
                                                      args.context, window)
        phases = moment_by_type[kind]
        qw = q.double()
        kw = k.double() * kgain.double()[:, :, None]
        if covariance is None:
            qgram, kgram = qw @ qw.mT, kw @ kw.mT
        else:
            qgram, kgram = ((w.float() @ covariance).double() @ w.mT for w in (qw, kw))
        hess, cross, target = coefficient_gram(kgram, kkeep, qgain, qkeep, phases)
        transform, before, after, steps = fit_rotation(qgram, hess, cross, target, qkeep, args.ridge)
        if args.unconstrained:
            # Same analytic objective and mask, with the original RMS compensation.
            # This control tests the influence of the projection norm constraint.
            unit = torch.eye(shape[1], device=args.device, dtype=hess.dtype).expand_as(hess)
            diagonal = hess.diagonal(dim1=-2, dim2=-1).sum(-1) / qkeep.sum(-1).clamp_min(1)
            delta = torch.linalg.solve(hess + (args.ridge * diagonal).clamp_min(1e-20)[:, None, None] * unit,
                                       cross - hess)
            transform = unit + delta
            terms = transform.mT @ hess @ transform + target
            mixed = transform.mT @ cross
            after = ((terms - mixed - mixed.mT) * qgram).sum(dim=(-1, -2)).clamp_min(0)
        if args.output is not None:
            rotated = (transform @ qw).reshape_as(teacher[qname]).to(q.dtype)
            remove = ~qkeep.flatten()
            if args.unconstrained:
                base = student[qname].clone()
                base[:int(qkeep.sum())] = rotated[~remove].cpu()
                student[qname] = base
            elif steps.any():
                compact, _, _ = query_weights(rotated, qgain.flatten(), remove, qplan["rank"], args.seed + layer,
                                              qplan.get("diagonal", False))
                student[qname] = compact.cpu().contiguous()
        diagnostics.append({
            "layer": layer + 1,
            "kind": kind,
            "original_error_by_head": before.tolist(),
            "repaired_error_by_head": after.tolist(),
            "strength_by_head": steps.tolist() if not args.unconstrained else None,
        })
        print(layer + 1, float(before.sum()), float(after.sum()), flush=True)

    record = {
        "source": str(args.pruned), "teacher": str(args.teacher), "parameters": original_count,
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "context": args.context, "embedding_prior_mix": args.embed_prior,
        "ridge": args.ridge, "same_qk_masks": True, "unconstrained": args.unconstrained,
        "source_config_sha256": file_hash(args.pruned / "config.json"),
        "source_mapping_sha256": file_hash(args.pruned / "mapping.json"),
        "layers": diagnostics,
    }
    if args.output is not None:
        if original_count != sum(t.numel() for t in student.values()):
            raise ValueError("The repair must preserve the pruned parameter count")
        record["model_sha256"] = write_student(student, metadata, args.pruned, args.output)
        dump(args.output / "mapping.json", record)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    dump(args.report, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--pruned", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--embed-prior", type=float, default=0.)
    parser.add_argument("--unconstrained", action="store_true")
    args = parser.parse_args()
    if (args.output is not None and args.pruned.resolve() == args.output.resolve()) or not 0 <= args.embed_prior <= 1:
        parser.error("Use a new output directory and an embedding mixture between zero and one")
    run(args)
