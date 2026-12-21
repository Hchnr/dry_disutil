"""Measure and allocate exact BF16 midpoint ties with a fixed energy target."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from drydistill.delta_geometry import nearby_values
from drydistill.fusion_baselines import CHUNK
from drydistill.fusion_export import Weights, _serialize, check_sources, finalize, groups
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_table
from scripts.ifeval_scalar_diag import generate, summarize

RULE = Path("configs/ifeval_midpoint_diag.json")
CAPACITY = REPORTS / "ifeval_midpoint_capacity.csv"
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_midpoint_diag")
WORKSPACE = Path("results/ifeval_fusion/midpoint_diag")


def midpoint(a, b, ref):
    target = (a.float() + b.float()) * 0.5
    nearest, step = nearby_values(target, ref.dtype)
    base = ref.float()
    initial = (nearest - base).square()
    energy_gain = (nearest + step - base).square() - initial
    ties = ((target - nearest) * 2 == step) & step.ne(0)
    eligible = ties & energy_gain.gt(0)
    singleton = eligible & nearest.eq(base) & (a.eq(ref) ^ b.eq(ref))
    return target, nearest, step, initial, energy_gain, ties, eligible, singleton


def models(rule):
    code, instructions, base = (
        Weights(Path("data/models") / name) for name in (*rule["donors"], rule["base"])
    )
    check_sources(code, instructions, base)
    return code, instructions, base


@torch.inference_mode()
def capacity(rule, device):
    sources = models(rule)
    rows = []
    for key in sources[2].keys:
        a, b, ref = [m.tensor(key, device).flatten() for m in sources]
        amounts = torch.zeros(3, dtype=torch.float64, device=device)
        counts = torch.zeros(3, dtype=torch.int64, device=device)
        for start in range(0, ref.numel(), CHUNK):
            s = slice(start, start + CHUNK)
            _, _, _, initial, gain, ties, feasible, singleton = midpoint(a[s], b[s], ref[s])
            amounts += torch.stack(
                [
                    initial.sum(dtype=torch.float64),
                    gain.masked_fill(~feasible, 0).sum(dtype=torch.float64),
                    gain.masked_fill(~singleton, 0).sum(dtype=torch.float64),
                ]
            )
            counts += torch.stack([ties.sum(), feasible.sum(), singleton.sum()])
        rows.append(
            {
                "weight": key,
                "parameters": ref.numel(),
                **dict(
                    zip(
                        ("nearest_energy", "upward_capacity", "erased_singleton_capacity"),
                        amounts.tolist(),
                        strict=True,
                    )
                ),
                **dict(
                    zip(("exact_ties", "upward_ties", "erased_singleton_ties"), counts.tolist(), strict=True)
                ),
            }
        )
    write_table(CAPACITY, rows)
    print(
        {
            k: math.fsum(r[k] for r in rows)
            for k in ("nearest_energy", "upward_capacity", "erased_singleton_capacity")
        },
        flush=True,
    )


def probabilities(rule):
    with CAPACITY.open(newline="") as stream:
        observed = list(csv.DictReader(stream))
    key = "target_rms_squared_norm"
    target = json.loads((REPORTS / "code-if-rms.json").read_text())["settings"][key]
    nearest, available, singleton = (
        math.fsum(float(row[k]) for row in observed)
        for k in ("nearest_energy", "upward_capacity", "erased_singleton_capacity")
    )
    increase = target - nearest
    if not 0 < increase <= available or not 0 < singleton < available:
        raise ValueError("the audited midpoint ties cannot satisfy the positive energy budget")
    preferential = min(increase / singleton, 1)
    remaining = (increase - preferential * singleton) / (available - singleton)
    uniform = increase / available
    ours, control = rule["models"]
    return target, nearest, {ours: (preferential, remaining), control: (uniform, uniform)}


@torch.inference_mode()
def export(rule, device):
    source = models(rule)
    target, nearest_energy, probs = probabilities(rule)
    torch_device = torch.device(device)
    started = time.perf_counter()
    generator = torch.Generator(device=torch_device).manual_seed(rule["sample_seed"])
    budget = {name: torch.zeros(5, device=torch_device, dtype=torch.float64) for name in probs}
    records, out = {}, {}
    for name in probs:
        folder = ARTIFACTS / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "fusion.json").exists():
            raise FileExistsError(folder)
        out[name] = folder
        records[name] = {
            "method": name,
            "sources": {k: m.provenance() for k, m in zip(("code", "if", "base"), source, strict=True)},
            "selection_rule_sha256": sha(RULE),
            "settings": {
                "capacity_table_sha256": sha(CAPACITY),
                "energy_target": target,
                "nearest_bf16_energy": nearest_energy,
                "erased_singleton_probability": probs[name][0],
                "other_eligible_probability": probs[name][1],
                "seed": rule["sample_seed"],
            },
            "sample_tokens": 0,
            "sample_forward_passes": 0,
            "gradient_steps": 0,
            "torch_version": str(torch.__version__),
            "device": str(device),
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
            "shards": {},
            "layers": [],
        }
    bundles = list(groups(source[0]))
    for index, (layer, is_ffn, keys) in enumerate(bundles, start=1):
        blocks = {name: {} for name in probs}
        for key in keys:
            tensors = [m.tensor(key, device) for m in source]
            a, b, ref = (t.flatten() for t in tensors)
            merged = {name: torch.empty_like(ref) for name in probs}
            for start in range(0, ref.numel(), CHUNK):
                s = slice(start, start + CHUNK)
                exact, nearest, step, original, gain, _, eligible, singleton = midpoint(a[s], b[s], ref[s])
                draws = torch.rand(nearest.shape, generator=generator, device=device)
                for name, (preferred, other) in probs.items():
                    keep = eligible & (draws < torch.where(singleton, preferred, other))
                    value = nearest + keep * step
                    err_near = (nearest - exact).square()
                    err_value = (value - exact).square()
                    budget[name] += torch.stack(
                        [
                            original.sum(dtype=torch.float64) + gain[keep].sum(dtype=torch.float64),
                            err_near.sum(dtype=torch.float64),
                            err_value.sum(dtype=torch.float64),
                            keep.sum(dtype=torch.float64),
                            (keep & singleton).sum(dtype=torch.float64),
                        ]
                    )
                    merged[name][s] = value.to(ref.dtype)
            for name, flat in merged.items():
                blocks[name][key] = flat.reshape_as(tensors[2])
        shard = f"model-{index:05d}-of-{len(bundles):05d}.safetensors"
        for name, record in records.items():
            _serialize(out[name], shard, blocks[name], record)
        if is_ffn:
            print("sealed layer", layer + 1, flush=True)
    for name, record in records.items():
        energy, min_mse, mse, count, only = budget[name].tolist()
        if abs(energy / target - 1) > rule["maximum_relative_energy_error"] or mse != min_mse:
            raise ValueError(
                f"energy matching or exact midpoint check failed for {name}: {energy=}, {mse=}, {min_mse=}"
            )
        record.update(
            {
                "bf16_update_squared_norm": energy,
                "rounding_squared_error": mse,
                "nearest_rounding_squared_error": min_mse,
                "flipped_midpoints": int(count),
                "restored_singletons": int(only),
                "batch_seconds": time.perf_counter() - started,
            }
        )
        finalize(name, source[0], out[name], {"results": str(REPORTS)}, record)
        print(name, "energy", energy, "target", target, "exact rounding squared error", mse, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("capacity", "export", "run", "report"))
    p.add_argument("model", nargs="?")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=12)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    rule = json.loads(RULE.read_text())
    verify("configs/generation.json", rule["generation_sha256"])
    verify(DIRECT_CONFIG, rule["ifeval_direct_sha256"])
    if args.action == "capacity":
        capacity(rule, args.device)
    elif args.action == "export":
        export(rule, args.device)
    elif args.action == "report":
        summarize(rule, workspace=WORKSPACE, stem="ifeval_midpoint")
    elif args.model in rule["models"]:
        generate(rule, args.device, args.model, rule_path=RULE, artifacts=ARTIFACTS, workspace=WORKSPACE)
    else:
        p.error("run requires one midpoint diagnostic model")


if __name__ == "__main__":
    main()
