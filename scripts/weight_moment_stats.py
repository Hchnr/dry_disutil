"""Measure teacher FFN weight tails and actual token-position energy concentration."""

import argparse
import csv
from pathlib import Path

import torch

from drydistill.single_probe import load
from drydistill.weight_moments import squared_contribution, text_features


def quantile_ratio(values):
    ranks = values.quantile(values.new_tensor([0.5, 0.99]))
    return float(ranks[1] / ranks[0].clamp_min(1e-30))


def raw_kurtosis(weight):
    centered = weight - weight.mean()
    squared = centered.square()
    return float(squared.square().mean() / squared.mean().square().clamp_min(1e-30))


def top_share(energy, fraction):
    count = max(1, round(fraction * len(energy)))
    return float(energy.topk(count).values.sum() / energy.sum().clamp_min(1e-30))


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    cfg = {"models": {"teacher": {"path": str(args.teacher)}}}
    model, tokenizer = load("teacher", cfg, args.device)
    acts, audit = text_features(args, tokenizer, model, "validation", args.documents)
    rows = []
    for i, block in enumerate(model.model.layers):
        mlp = block.mlp
        gate = mlp.gate_proj.weight.float()
        up = mlp.up_proj.weight.float()
        down = mlp.down_proj.weight.float()
        g, u, d = gate.norm(dim=1), up.norm(dim=1), down.norm(dim=0)
        score = (g * u * d).square()
        input_gain = block.post_attention_layernorm.weight.float().abs()
        bias = block.self_attn.v_proj.bias
        hidden = acts.pop(i).to(args.device).float().reshape(args.documents, args.length, len(gate))
        first = hidden[:, 0]
        body = hidden[:, 1:].flatten(0, 1)
        first_energy = squared_contribution(first, d.square())
        body_energy = squared_contribution(body, d.square())
        # By paired document, prefix/body ratios use per-token averages.
        projected = hidden @ down.T
        hidden_rms = hidden.square().mean(-1).sqrt()
        residual_rms = projected.square().mean(-1).sqrt()
        row = {
            "model": args.teacher.name,
            "layer": i + 1,
            "validation_sha256": audit["sha256"],
            "gate_norm_p99_over_p50": quantile_ratio(g),
            "up_norm_p99_over_p50": quantile_ratio(u),
            "down_norm_p99_over_p50": quantile_ratio(d),
            "path_norm_p99_over_p50": quantile_ratio(g * u * d),
            "path_top1_energy_share": top_share(score, 0.01),
            "gate_element_kurtosis": raw_kurtosis(gate),
            "up_element_kurtosis": raw_kurtosis(up),
            "down_element_kurtosis": raw_kurtosis(down),
            "post_attention_gain_p99_over_p50": quantile_ratio(input_gain),
            "has_value_bias": bias is not None,
            "value_bias_rms": None if bias is None else float(bias.float().square().mean().sqrt()),
            "first_channel_top1_energy_share": top_share(first_energy, 0.01),
            "body_channel_top1_energy_share": top_share(body_energy, 0.01),
            "first_channel_top5_energy_share": top_share(first_energy, 0.05),
            "body_channel_top5_energy_share": top_share(body_energy, 0.05),
            "first_swiglu_rms": float(hidden_rms[:, 0].mean()),
            "body_swiglu_rms": float(hidden_rms[:, 1:].mean()),
            "first_over_body_swiglu_rms": float((hidden_rms[:, 0] / hidden_rms[:, 1:].mean(-1)).mean()),
            "first_ffn_output_rms": float(residual_rms[:, 0].mean()),
            "body_ffn_output_rms": float(residual_rms[:, 1:].mean()),
            "first_over_body_ffn_output_rms": float((residual_rms[:, 0] / residual_rms[:, 1:].mean(-1)).mean()),
            "first_over_body_channel_energy": float(first_energy.sum() / body_energy.sum().clamp_min(1e-30)),
        }
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--documents", type=int, default=4)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261217)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
