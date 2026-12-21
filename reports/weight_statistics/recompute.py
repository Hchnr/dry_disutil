"""Small CPU-only audits for the weight distribution report."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path("data/models")
OUT = Path("reports/weight_statistics")
OLMO = ("olmo-base", "olmo-math", "olmo-code")


def save(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def scalar(name, layer, projection, weight):
    x = weight.float().reshape(-1)
    deviation, mean = torch.std_mean(x, correction=0)
    z = (x - mean) / deviation
    magnitude = z.abs()
    energy = z.square()
    result = {
        "checkpoint": name,
        "layer": layer,
        "projection": projection,
        "entries": x.numel(),
        "mean": float(mean),
        "std": float(deviation),
        "abs_mean_over_std": float(mean.abs() / deviation),
        "max_abs_z": float(magnitude.max()),
    }
    for threshold in (3, 5):
        mask = magnitude > threshold
        result[f"fraction_gt_{threshold}_std"] = float(mask.float().mean())
        result[f"centered_energy_gt_{threshold}_std"] = float(energy[mask].sum() / energy.sum())
    return result


def qwen_and_pythia():
    out = []
    with safe_open(ROOT / "qwen/model.safetensors", framework="pt", device="cpu") as file:
        for layer in (1, 3, 4, 12, 24):
            for part in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                name = f"model.layers.{layer - 1}.{part}.weight"
                out.append(scalar("qwen", layer, part, file.get_tensor(name)))
    for checkpoint in ("pythia-weight-seed1-corrected", "pythia-weight-seed2-corrected"):
        weights = torch.load(
            ROOT / checkpoint / "pytorch_model.bin", mmap=True, map_location="cpu", weights_only=True
        )
        for layer in (1, 6, 12):
            for part in ("attention.query_key_value", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"):
                name = f"gpt_neox.layers.{layer - 1}.{part}.weight"
                out.append(scalar(checkpoint, layer, part, weights[name]))
    return out


def within_row_tails(checkpoints, projections):
    """Separate element tails within projected coordinates from differences in row scale."""
    records = []
    for checkpoint, layers in checkpoints:
        root = ROOT / checkpoint
        index = root / "model.safetensors.index.json"
        shards = json.loads(index.read_text())["weight_map"] if index.exists() else {}
        if layers is None:
            config = json.loads((root / "config.json").read_text())
            layers = range(1, config["num_hidden_layers"] + 1)
        for layer in layers:
            for projection in projections:
                name = f"model.layers.{layer - 1}.{projection}.weight"
                with safe_open(root / shards.get(name, "model.safetensors"), framework="pt", device="cpu") as file:
                    weight = file.get_tensor(name).float()
                raw = scalar(checkpoint, layer, projection, weight)
                row_std, row_mean = torch.std_mean(weight, dim=1, correction=0)
                variable = row_std > 0
                within = (weight[variable] - row_mean[variable, None]) / row_std[variable, None]
                normalized = scalar(checkpoint, layer, projection, within)
                records.append({
                    "checkpoint": checkpoint,
                    "layer": layer,
                    "projection": projection,
                    "rows": len(row_std),
                    "constant_rows": int((~variable).sum()),
                    "row_std_p50": float(torch.quantile(row_std, 0.50)),
                    "row_std_p99": float(torch.quantile(row_std, 0.99)),
                    "matrix_frac_gt_3std": raw["fraction_gt_3_std"],
                    "matrix_energy_gt_3std": raw["centered_energy_gt_3_std"],
                    "row_scaled_frac_gt_3std": normalized["fraction_gt_3_std"],
                    "row_scaled_energy_gt_3std": normalized["centered_energy_gt_3_std"],
                })
    return records


def olmo_query():
    rows, tails, memberships, reference_masks = [], [], {}, {}
    for checkpoint in OLMO:
        root = ROOT / checkpoint
        metadata = json.loads((root / "config.json").read_text())
        heads = metadata["num_attention_heads"]
        yarn = metadata["rope_scaling"]["attention_factor"]
        shards = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        for layer in (1, 2):
            base = f"model.layers.{layer - 1}.self_attn."
            key = base + "q_proj.weight"
            gain_key = base + "q_norm.weight"
            key_gain = base + "k_norm.weight"
            with safe_open(root / shards[key], framework="pt", device="cpu") as weight_file:
                x = weight_file.get_tensor(key).float()
            with safe_open(root / shards[gain_key], framework="pt", device="cpu") as gain_file:
                gain = gain_file.get_tensor(gain_key).reshape(-1).float()
            with safe_open(root / shards[key_gain], framework="pt", device="cpu") as gain_file:
                k_gain = gain_file.get_tensor(key_gain).reshape(-1).float()
            norms = x.norm(dim=1)
            energy = norms.square()
            projected_energy = energy * gain.square()
            low = norms < 0.01
            low_small_gain = low & (gain.abs() < 1e-6)
            assert heads == metadata["num_key_value_heads"]
            head_dim = gain.numel() // heads
            k_peaks = k_gain.abs().reshape(heads, head_dim).amax(dim=1)
            q_peaks = (gain.abs() * low_small_gain).reshape(heads, head_dim).amax(dim=1)
            score_bound = (q_peaks * k_peaks).max() * math.sqrt(gain.numel() * k_gain.numel() / head_dim)
            low_heads = set(
                (norms.reshape(heads, -1).median(1).values < 0.01).nonzero(as_tuple=True)[0].add(1).tolist()
            )
            reference_masks.setdefault(layer, low)
            same_as_base = int((low == reference_masks[layer]).sum())
            memberships[checkpoint, layer] = low_heads
            rows.append(
                {
                    "checkpoint": checkpoint,
                    "layer": layer,
                    "rows": len(norms),
                    "row_norm_lt_0_01": int(low.sum()),
                    "row_norm_mask_agreement_with_base": same_as_base,
                    "row_norm_p50": float(torch.quantile(norms, 0.5)),
                    "row_norm_p99": float(torch.quantile(norms, 0.99)),
                    "low_row_weight_energy_fraction": float(energy[low].sum() / energy.sum()),
                    "low_row_weight_energy_fraction_scaled_by_qnorm_gain": float(
                        projected_energy[low].sum() / projected_energy.sum()
                    ),
                    "low_row_qnorm_gain_median": float(gain[low].median()),
                    "other_row_qnorm_gain_median": float(gain[~low].median()),
                    "heads": heads,
                    "heads_with_low_median_query_row_norm": len(low_heads),
                    "low_row_and_abs_query_gain_lt_1e_6": int(low_small_gain.sum()),
                    "yarn_attention_factor": yarn,
                    "unit_rope_score_change_bound_from_post_normalization_mask": float(score_bound),
                    "worst_score_change_bound_from_post_normalization_mask": float(score_bound) * yarn**2,
                }
            )
            tails.append(scalar(checkpoint, layer, "self_attn.q_proj", x))
    return rows, tails, memberships


def measured_head_energy(memberships):
    with Path("reports/olmo/heads.csv").open() as f:
        observed = list(csv.DictReader(f))
    out = []
    for checkpoint, member in (("olmo-math", "a"), ("olmo-code", "b")):
        for layer in (1, 2):
            group = memberships[checkpoint, layer]
            for domain in ("general", "math", "code"):
                for split in ("discovery", "replication"):
                    heads = {
                        int(r["head"]): float(r[f"{member}_rms"]) ** 2
                        for r in observed
                        if int(r["layer"]) == layer and r["domain"] == domain and r["split"] == split
                    }
                    out.append(
                        {
                            "checkpoint": checkpoint,
                            "layer": layer,
                            "domain": domain,
                            "split": split,
                            "heads_with_low_median_query_row_norm": len(group),
                            "observed_pre_o_activation_energy_fraction_of_these_heads": sum(
                                heads[i] for i in group
                            )
                            / sum(heads.values()),
                        }
                    )
    return out


def olmo_head_logit_bounds():
    """Use the RMSNorm gain to bound allowed-position logits in real arithmetic."""
    rows = []
    for checkpoint in OLMO:
        root = ROOT / checkpoint
        cfg = json.loads((root / "config.json").read_text())
        nh, nk = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        yarn = cfg["rope_scaling"]["attention_factor"]
        shards = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        for layer in range(1, cfg["num_hidden_layers"] + 1):
            peaks = []
            sizes = []
            for projection, count in (("q", nh), ("k", nk)):
                key = f"model.layers.{layer - 1}.self_attn.{projection}_norm.weight"
                with safe_open(root / shards[key], framework="pt", device="cpu") as file:
                    gain = file.get_tensor(key).float().abs()
                peaks.append(gain.reshape(count, -1).amax(dim=1))
                sizes.append(len(gain))
            head_dim = sizes[0] // nh
            assert sizes[1] // nk == head_dim and nh % nk == 0
            q, k = peaks
            k = k.repeat_interleave(nh // nk)
            for i, (a, b) in enumerate(zip(q, k, strict=True), 1):
                unscaled = math.sqrt(sizes[0] * sizes[1] / head_dim) * float(a) * float(b)
                rows.append(
                    {
                        "checkpoint": checkpoint,
                        "layer": layer,
                        "head": i,
                        "max_abs_query_gain": float(a),
                        "max_abs_key_gain": float(b),
                        "yarn_attention_factor": yarn,
                        "unit_rope_max_abs_unmasked_logit_bound": unscaled,
                        "max_abs_unmasked_logit_bound": unscaled * yarn**2,
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-layer-qk", action="store_true", help="Audit Q/K in every layer of four checkpoints.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    qk_projections = ("self_attn.q_proj", "self_attn.k_proj")
    if args.all_layer_qk:
        checkpoints = [(name, None) for name in ("olmo-base", "olmo2-7b", "qwen", "qwen-1.5b")]
        save("all_layer_qk_tails.csv", within_row_tails(checkpoints, qk_projections))
        return

    query, tail, membership = olmo_query()
    save("olmo_query_rows.csv", query)
    save("olmo_query_head_activations.csv", measured_head_energy(membership))
    save("olmo_attention_logit_bounds.csv", olmo_head_logit_bounds())
    save("scalar_tails.csv", qwen_and_pythia() + tail)
    sampled_layers = (("qwen", (1, 3, 4, 12, 24)), ("olmo-base", (1, 2, 8, 16, 24, 32)))
    save("within_row_tails.csv", within_row_tails(sampled_layers, (*qk_projections, "mlp.gate_proj")))


if __name__ == "__main__":
    main()
