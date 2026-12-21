"""Check whether nearby native RoPE frequencies share usable Q/K rank."""

import argparse
import csv
from pathlib import Path
from statistics import median

import torch
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.query_compact import read_weights


def complex_rows(weight, gain, heads, cutoff):
    weight = weight.float() * gain.float().masked_fill(gain.abs() < cutoff, 0)[:, None]
    halves = weight.reshape(heads, 2, -1, weight.shape[-1])
    return torch.complex(halves[:, 0], halves[:, 1])


def adjacent_rank_one_tail(query, key):
    """Squared singular values of sums of adjacent complex rank-one operators."""
    qn, kn = [x.abs().square().sum(-1).double() for x in (query, key)]
    qc, kc = [
        (x[:, :-1].conj() * x[:, 1:]).sum(-1).to(torch.complex128)
        for x in (query, key)
    ]
    first = qn[:, :-1] * kn[:, :-1]
    second = qn[:, 1:] * kn[:, 1:]
    trace = first + second + 2 * (qc * kc.conj()).real
    determinant = (qn[:, :-1] * qn[:, 1:] - qc.abs().square()).clamp_min(0) * (
        kn[:, :-1] * kn[:, 1:] - kc.abs().square()
    ).clamp_min(0)
    root = (trace.square() - 4 * determinant).clamp_min(0).sqrt()
    smallest = 2 * determinant / (trace + root).clamp_min(1e-30)
    return smallest, trace, torch.minimum(first, second)


@torch.inference_mode()
def run(args):
    cfg = AutoConfig.from_pretrained(args.teacher, local_files_only=True)
    if cfg.model_type != "olmo3" or cfg.num_attention_heads != cfg.num_key_value_heads:
        raise ValueError("This scan assumes OLMo with aligned Q/K heads")
    frequencies = Olmo3RotaryEmbedding(cfg).inv_freq.double().abs()
    gap = (frequencies[1:] - frequencies[:-1]).abs()
    state = read_weights(args.teacher)
    rows = []
    for layer in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{layer}.self_attn."
        q, k = (
            complex_rows(state[prefix + name + "_proj.weight"], state[prefix + name + "_norm.weight"],
                         cfg.num_attention_heads, args.cutoff)
            for name in ("q", "k")
        )
        tail, energy, weak = adjacent_rank_one_tail(q, k)
        eligible = (weak > 0) & (energy > 0)
        for head, coordinate in eligible.nonzero().tolist():
            freq_gap = float(gap[coordinate])
            rows.append({
                "layer": layer + 1, "head": head, "adjacent_plane": coordinate,
                "phase_gap_4096_rad": freq_gap * 4096,
                "phase_gap_8192_rad": freq_gap * 8192,
                "rank_one_error_over_pair": float(tail[head, coordinate] / energy[head, coordinate]),
                "rank_one_error_over_drop_weaker": float(tail[head, coordinate] / weak[head, coordinate]),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for context in (4096, 8192):
        for phase_limit in (0.05, 0.1, 0.25, 0.5, 1.0):
            selected = [r for r in rows if r[f"phase_gap_{context}_rad"] <= phase_limit]
            stats = {
                "context": context, "max_phase_radians": phase_limit, "eligible_pairs": len(selected),
                "median_error_over_pair": median(r["rank_one_error_over_pair"] for r in selected),
                "median_error_over_drop_weaker": median(r["rank_one_error_over_drop_weaker"] for r in selected),
            }
            for fraction in (.5, .75, .9, 1.0):
                previous = {}
                count = 0
                for row in selected:
                    head = row["layer"], row["head"]
                    plane = row["adjacent_plane"]
                    if row["rank_one_error_over_drop_weaker"] <= fraction and plane > previous.get(head, -2) + 1:
                        previous[head] = plane
                        count += 1
                stats[f"max_nonoverlap_error_le_{fraction:g}"] = count
            summary.append(stats)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--output", type=Path, default=Path("results/query_compact_frontier_plane/nearby_planes.csv"))
    parser.add_argument("--summary", type=Path, default=Path("reports/query_compact/frontier_nearby_planes.csv"))
    parser.add_argument("--cutoff", type=float, default=0.001)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
