"""Compare selective input-column mixing with a histogram-matched shuffled control."""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import torch

from drydistill.fusion_export import Weights, _serialize, check_sources, finalize, groups

METHODS = ("code-if-select", "code-if-columns-shuffled")
PROJECTION = re.compile(r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)\.weight$")


def normalized_energy(energy):
    return energy / energy.mean().clamp_min(1e-30)


def energy_coefficients(energy_a, energy_b, quantile=0.75, ownership=0.8, owner_weight=0.75):
    a_score, b_score = normalized_energy(energy_a), normalized_energy(energy_b)
    total = a_score + b_score
    a_private = (a_score >= ownership * total) & (energy_a >= energy_a.quantile(quantile))
    b_private = (b_score >= ownership * total) & (energy_b >= energy_b.quantile(quantile))
    weights = torch.full_like(a_score, 0.5)
    weights[a_private & (total > 0)] = owner_weight
    weights[b_private & (total > 0)] = 1 - owner_weight
    return weights


def column_coefficients(a, b, quantile=0.75, ownership=0.8, owner_weight=0.75):
    """Mask input columns with concentrated and relatively private update energy."""
    return energy_coefficients(a.square().sum(0), b.square().sum(0), quantile, ownership, owner_weight)


def one_projection(a, b, base, args, seed):
    reference = base.float()
    d_a, d_b = a.float() - reference, b.float() - reference
    coeff = column_coefficients(d_a, d_b, args.quantile, args.ownership, args.owner_weight)
    permutation = torch.randperm(
        coeff.numel(), device=coeff.device, generator=torch.Generator(device=coeff.device).manual_seed(seed)
    )
    actual = (reference + coeff * d_a + (1 - coeff) * d_b).to(base.dtype)
    shuffled = (reference + coeff[permutation] * d_a + (1 - coeff[permutation]) * d_b).to(base.dtype)
    baseline = (0.5 * (a.float() + b.float())).to(base.dtype)
    code_cols, if_cols = coeff > 0.5, coeff < 0.5
    scale_code = d_a.square().sum(0)
    scale_if = d_b.square().sum(0)
    audit = {
        "columns": len(coeff),
        "code_columns": int(code_cols.sum()),
        "if_columns": int(if_cols.sum()),
        "code_update_energy_on_code_columns": float(
            scale_code[code_cols].sum() / scale_code.sum().clamp_min(1e-30)
        ),
        "if_update_energy_on_if_columns": float(scale_if[if_cols].sum() / scale_if.sum().clamp_min(1e-30)),
        "changed_vs_bf16_mean": int((actual != baseline).sum()),
        "shuffled_changed_vs_bf16_mean": int((shuffled != baseline).sum()),
        "entries": actual.numel(),
    }
    return (actual, shuffled), audit


@torch.inference_mode()
def assemble(args):
    cfg = json.loads(args.config.read_text())
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(4)
    started = time.perf_counter()
    code, instructions, base = (Weights(cfg[k]) for k in ("math", "code", "base"))
    check_sources(code, instructions, base)
    sources = {
        k: obj.provenance() for k, obj in (("code", code), ("instructions", instructions), ("base", base))
    }
    cfg["results"] = str(args.output)
    settings = {
        "seed": args.seed,
        "active_column_energy_quantile": args.quantile,
        "normalized_ownership_threshold": args.ownership,
        "owner_weight": args.owner_weight,
    }
    folders, manifests = {}, {}
    for method in METHODS:
        folder = args.artifacts / method
        folder.mkdir(parents=True)
        folders[method] = folder
        manifests[method] = {
            "method": method,
            "sources": sources,
            "settings": settings,
            "sample_tokens": 0,
            "sample_forward_passes": 0,
            "gradient_steps": 0,
            "argv": sys.argv,
            "torch_version": str(torch.__version__),
            "device": str(device),
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
            "shards": {},
            "layers": [],
        }

    args.output.mkdir(parents=True, exist_ok=True)
    audits = []
    grouping = list(groups(code))
    for ordinal, (layer, is_ffn, keys) in enumerate(grouping, start=1):
        filename = f"model-{ordinal:05d}-of-{len(grouping):05d}.safetensors"
        blocks = ({}, {})
        changed = False
        for index, key in enumerate(keys):
            a, b = [m.tensor(key, device) for m in (code, instructions)]
            match = PROJECTION.match(key)
            if match:
                w0 = base.tensor(key, device)
                values, audit = one_projection(a, b, w0, args, args.seed + ordinal * 32 + index)
                audits.append({"layer": layer + 1, "projection": match[2], **audit})
                changed = True
            else:
                average = ((a.float() + b.float()) * 0.5).to(a.dtype)
                values = average, average
            for state, values_for_state in zip(blocks, values, strict=True):
                state[key] = values_for_state
        saved = None
        for method, weights in zip(METHODS, blocks, strict=True):
            saved = _serialize(
                folders[method], filename, weights, manifests[method], saved if not changed else None
            )
        if is_ffn:
            print(
                "selective layer", layer + 1, "seconds", round(time.perf_counter() - started, 2), flush=True
            )
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    for method in METHODS:
        row = manifests[method]
        row.update(
            batch_methods=list(METHODS),
            batch_seconds=elapsed,
            batch_peak_gpu_bytes=peak,
            mapping_and_write_seconds=elapsed,
            shared_pair_scoring_seconds=0.0,
        )
        finalize(method, code, folders[method], cfg, row)
    table = args.output / "selective_columns.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audits[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(audits)
    print("sealed", *METHODS, len(audits), "matrices", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("results/ifeval_fusion/code_if_config.json"))
    p.add_argument("--artifacts", type=Path, default=Path("/tmp/dry_disutil_20261218/ifeval_selective"))
    p.add_argument("--output", type=Path, default=Path("reports/delta_geometry"))
    p.add_argument("--device", default="cuda:5")
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--quantile", type=float, default=0.75)
    p.add_argument("--ownership", type=float, default=0.8)
    p.add_argument("--owner-weight", type=float, default=0.75)
    args = p.parse_args()
    if not (0 <= args.quantile <= 1 and 0.5 < args.ownership <= 1 and 0.5 < args.owner_weight <= 1):
        p.error("invalid bounded column selection settings")
    assemble(args)


if __name__ == "__main__":
    main()
