"""Measure a weight-only shared Q/K basis under the existing FFN-funded row cost."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from scipy.linalg import eigh

from drydistill.query_compact import read_weights
from scripts import export_olmo31_lag_operator_swaps as lag
from scripts.ifeval_run import sha, verify

REPORT = lag.REPORT / "shared_high_band_factor"
LOCK, RESULT = (REPORT / name for name in ("protocol.json", "spectrum.json"))
PER_LAYER = 64 * 3 * 4096
READ, WRITE = lag.READ, lag.WRITE


def freeze():
    source = READ(lag.LOCK)
    files = (Path(__file__), lag.LOCK, Path(source["source_compact"]["path"]) / "config.json")
    plan = {
        "pins": {str(f): sha(f) for f in files},
        "source_action_config": str(files[-1]),
        "dense": source["dense"],
        "budget_per_layer_parameters": PER_LAYER,
        "layer_count": 32,
        "scope": "Shared input basis from the gain-weighted dense omitted highest-frequency Q/K rows on "
                 "this frozen action mask. Pay for one input basis and both unweighted coefficient matrices "
                 "from the same layer-local 64 FFN channel cost as full-row add-back. Record exact gain-weighted "
                 "residual after BF16 basis and coefficient storage with FP32 reconstruction; no prompt, "
                 "model forward, softmax or decoder inference is used. Compare with a separate unweighted "
                 "fit under the same physical cost. No checkpoint is exported by this audit.",
    }
    WRITE(LOCK, plan)
    return plan


def weighted_root(raw, gains, rank):
    w = raw.double() * gains.double()[:, None]
    gram = w @ w.T
    spectrum, left = eigh(
        gram.numpy(), subset_by_index=(len(w) - rank, len(w) - 1), driver="evr",
    )
    sigma_sq = torch.from_numpy(spectrum)
    right = w.T @ torch.from_numpy(left)
    right = right / sigma_sq.clamp_min(1e-30).sqrt()
    return right.float(), float(sigma_sq.sum() / gram.trace())


def reconstruction(raw, gains, basis):
    fact = (raw @ basis).bfloat16().float()
    restored = fact @ basis.bfloat16().float().T
    energy = (raw * gains[:, None]).double().square().sum()
    omitted = ((raw - restored) * gains[:, None]).double().square().sum()
    ordinary = (raw - restored).double().square().sum()
    return [float(x) for x in (energy, omitted, ordinary)]


@torch.inference_mode()
def run():
    plan = freeze()
    dense_root = Path(plan["dense"]["path"])
    files = [(dense_root / name, h) for name, h in plan["dense"]["shards"].items()]
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda item: verify(*item), files))
    source = READ(plan["source_action_config"])
    dense = read_weights(dense_root)
    hidden, heads = source["hidden_size"], source["num_attention_heads"]
    width = hidden // heads
    slot = torch.arange(hidden)
    band = slot.remainder(width // 2) < width // 8
    rows = []
    for i, kind in enumerate(source["layer_types"]):
        omitted, gains, counts, energies = [], [], [], []
        for side, name in lag.SIDES.items():
            prefix = f"model.layers.{i}.self_attn.{side}"
            source_mask = torch.ones(hidden, dtype=torch.bool)
            source_mask[source[name][i]["keep"]] = False
            wanted = source_mask & band
            w, g = [dense[prefix + s].float() for s in ("_proj.weight", "_norm.weight")]
            counts.append(int(wanted.sum()))
            omitted.append(w[wanted])
            gains.append(g[wanted])
            energies.append(float((w[band] * g[band, None]).double().square().sum()))
        weight, gain = torch.cat(omitted), torch.cat(gains)
        width_cost = hidden + len(weight)
        rank = min(len(weight), PER_LAYER // width_cost)
        first, spectrum = weighted_root(weight, gain, rank)
        control, _ = weighted_root(weight, torch.ones_like(gain), rank)
        effective, removed, unscaled = reconstruction(weight, gain, first)
        _, control_removed, control_unscaled = reconstruction(weight, gain, control)
        row = {"layer": i, "type": kind, "omitted_qk_rows": counts, "rank": rank,
               "factor_parameters": width_cost * rank, "dense_high_band_gain_energy": sum(energies),
               "removed_high_band_gain_energy": effective, "bf16_weighted_residual_energy": removed,
               "bf16_unweighted_residual_energy": control_removed,
               "ungained_residual_weighted_fit": unscaled, "ungained_residual_unweighted_fit": control_unscaled,
               "ideal_gain_energy_fraction": spectrum}
        rows.append(row)
        print(i, kind, counts, rank, round(100 * (1 - removed / effective), 3), flush=True)
    totals = {}
    for group in ("all", "full_attention", "sliding_attention"):
        selected = [r for r in rows if group in ("all", r["type"])]
        dense, omitted, weighted_error, control_error, count = [
            sum(r[k] for r in selected) for k in (
                "dense_high_band_gain_energy", "removed_high_band_gain_energy", "bf16_weighted_residual_energy",
                "bf16_unweighted_residual_energy", "factor_parameters",
            )
        ]
        totals[group] = {
            "baseline_omitted_share_pct": 100 * omitted / dense,
            "gain_weighted_after_omitted_share_pct": 100 * weighted_error / dense,
            "raw_svd_after_omitted_share_pct": 100 * control_error / dense,
            "weighted_recovered_missing_pct": 100 * (1 - weighted_error / omitted),
            "unweighted_recovered_missing_pct": 100 * (1 - control_error / omitted),
            "factor_parameters": count, "exact_layer_budget": len(selected) * PER_LAYER,
        }
    WRITE(RESULT, {"protocol_sha256": sha(LOCK), "layers": rows, "totals": totals})
    print(RESULT, sha(RESULT), totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    run()
