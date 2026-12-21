"""Test fixed-energy IF transplants in two final Code output projections."""

import argparse
import time
from contextlib import chdir
from pathlib import Path

from drydistill.generation import run as generate_code
from drydistill.olmo_decode import decoder_layer_rope
from scripts.ifeval_anchor_layer_rope import DECISION as OLD_DECISION
from scripts.ifeval_anchor_layer_rope import LOCK as OLD_LOCK
from scripts.ifeval_anchor_layer_rope import PLAN as OLD_PLAN
from scripts.ifeval_anchor_layer_rope import ROOT as OLD_ROOT
from scripts.ifeval_anchor_layer_rope import aliases, pinned_runner, ref_model
from scripts.ifeval_anchor_layer_rope import verify_lock as verify_prior
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json, write_table

PLAN = Path("configs/ifeval_output_layer_rope.json")
LOCK = REPORTS / "ifeval_output_layer_rope_lock.json"
DECISION = REPORTS / "ifeval_output_layer_rope_decision.json"
ROOT = Path("results/ifeval_fusion/output_layer_rope")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_output_layer_rope")


def verify_previous(plan):
    verify(OLD_DECISION, plan["old_decision_sha256"])
    verify(OLD_LOCK, plan["old_lock_sha256"])
    earlier = read_json(OLD_PLAN)
    if plan["advance_if_all"] != earlier["advance_if_all"] or aliases(plan) != aliases(earlier):
        raise ValueError("the original diagnostics must retain their thresholds and references")
    verify_prior(earlier)


def prepare():
    (ROOT / "artifacts/f").mkdir(parents=True, exist_ok=True)
    for link, target in ((ROOT / "configs", Path("configs")), (ROOT / "data", Path("data"))):
        if not link.is_symlink():
            link.symlink_to(target.resolve(), target_is_directory=True)
        if link.resolve() != target.resolve():
            raise ValueError(f"unexpected path {link}")


def freeze(plan):
    if LOCK.exists():
        raise FileExistsError(LOCK)
    verify_previous(plan)
    prepare()
    archives = {}
    for name in aliases(plan):
        for folder, suffix in (
            (OLD_ROOT / "results/generation" / name, "diag.jsonl"),
            (OLD_ROOT / "ifeval" / name, "rows.jsonl"),
        ):
            archived = folder / suffix
            archives[str(archived)] = sha(archived)
    write_json(LOCK, {"plan_sha256": sha(PLAN), "archived_output_sha256": archives})


def verify_lock(plan):
    verify_previous(plan)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    for path, digest in lock["archived_output_sha256"].items():
        verify(path, digest)


def directions(anchor, donor, base, rank, oversample, niter):
    import torch

    width = min(*anchor.shape, rank + oversample)
    raw = donor - anchor
    code = torch.svd_lowrank(anchor - base, q=width, niter=niter)[0][:, :rank].contiguous()
    opposed = code @ (code.T @ raw)
    untouched = raw - opposed
    private = torch.svd_lowrank(untouched, q=width, niter=niter)[0][:, :rank].contiguous()
    private = torch.linalg.qr(private - code @ (code.T @ private)).Q
    return (raw, private @ (private.T @ untouched), opposed), code


def cast_with_energy(anchor, update, scale, dtype):
    import torch

    weight = (anchor + update * scale).to(dtype)
    return weight, float((weight.float() - anchor).square().sum(dtype=torch.float64))


def match_bf16_energy(anchor, update, dtype, cap, target, binary_steps, seed):
    import torch

    high_weight, high_energy = cast_with_energy(anchor, update, cap, dtype)
    if high_energy < target:
        raise ValueError("requested weight-space displacement exceeds the frozen step cap")
    if high_energy == target:
        return high_weight, {"low_scale": cap, "high_scale": cap, "boundary_changes": 0}
    lo, hi = 0.0, cap
    low_weight, low_energy = anchor.to(dtype), 0.0
    for _ in range(binary_steps):
        scale = (lo + hi) * 0.5
        weights, energy = cast_with_energy(anchor, update, scale, dtype)
        if energy <= target:
            lo, low_weight, low_energy = scale, weights, energy
        else:
            hi, high_weight = scale, weights
    count = 0
    if low_energy < target:
        first, second = low_weight.flatten(), high_weight.flatten()
        reference = anchor.flatten()
        delta = (second.float() - reference).square() - (first.float() - reference).square()
        changed = delta.gt(0).nonzero().flatten()
        generator = torch.Generator(device=anchor.device).manual_seed(seed)
        changed = changed[torch.randperm(changed.numel(), generator=generator, device=anchor.device)]
        total = delta[changed].cumsum(dim=0, dtype=torch.float64)
        if total.numel():
            upper = int(torch.searchsorted(total, target - low_energy).clamp(max=total.numel() - 1))
            before = 0.0 if upper == 0 else float(total[upper - 1])
            remainder = target - low_energy
            count = upper + int(abs(float(total[upper]) - remainder) < abs(before - remainder))
            first[changed[:count]] = second[changed[:count]]
    return low_weight, {"low_scale": lo, "high_scale": hi, "boundary_changes": count}


def module_candidates(plan, key, sources, device, seed):
    import torch

    a, i, b = [s.tensor(key, device) for s in sources]
    anchor, donor, base = a.float(), i.float(), b.float()
    updates, code_basis = directions(
        anchor,
        donor,
        base,
        plan["output_rank"],
        plan["svd_oversample"],
        plan["svd_power_iterations"],
    )
    caps = (
        plan["base_coefficient_cap"],
        plan["projected_coefficient_cap"],
        plan["projected_coefficient_cap"],
    )
    energies = [
        cast_with_energy(anchor, step, cap, a.dtype)[1] for step, cap in zip(updates, caps, strict=True)
    ]
    target = min(energies)
    if target <= 0:
        raise ValueError(f"no common positive BF16 budget for {key}")
    weights, audit = {}, []
    for j, (name, step, cap) in enumerate(zip(plan["candidates"], updates, caps, strict=True)):
        result, details = match_bf16_energy(
            anchor, step, a.dtype, cap, target, plan["energy_binary_steps"], seed + j
        )
        actual = result.float() - anchor
        realized = float(actual.square().sum(dtype=torch.float64))
        if abs(realized / target - 1) > plan["maximum_relative_bf16_budget_error"]:
            raise ValueError(f"failed to match the BF16 energy budget for {key}: {realized} vs {target}")
        fraction = float((code_basis.T @ actual).square().sum(dtype=torch.float64)) / realized
        weights[name] = result.cpu()
        audit.append(
            {
                "model": name,
                "weight": key,
                "changed_weights": int(actual.ne(0).sum()),
                "target_squared_displacement": target,
                "actual_squared_displacement": realized,
                "protected_code_energy_fraction": fraction,
                "unscaled_direction_squared_norm": float(step.square().sum(dtype=torch.float64)),
                **details,
            }
        )
    return weights, audit


def export(plan, device):
    import torch
    from safetensors import safe_open

    from drydistill.fusion_export import Weights, _serialize, check_sources, finalize

    verify_lock(plan)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(plan["bootstrap_seed"])
    device = torch.device(device)
    sources = tuple(Weights(ref_model(plan[k])) for k in ("anchor", "donor", "base"))
    code = sources[0]
    check_sources(*sources)
    provenance = {k: m.provenance() for k, m in zip(("code", "if", "base"), sources, strict=True)}
    started = time.perf_counter()
    replacements, audit = {}, []
    with torch.inference_mode():
        for index, key in enumerate(plan["projection_keys"]):
            replacement, stats = module_candidates(
                plan, key, sources, device, plan["bootstrap_seed"] + 10 * index
            )
            replacements[key] = replacement
            audit.extend(stats)
            print(key, stats, flush=True)
        write_table(REPORTS / "ifeval_output_layer_rope_geometry.csv", audit)
        grouping = {shard: [] for shard in sorted(set(code.mapping.values()))}
        for key in code.keys:
            grouping[code.mapping[key]].append(key)
        for name in plan["candidates"]:
            folder = ARTIFACTS / name
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "fusion.json").exists():
                raise FileExistsError(folder)
            record = {
                "method": name,
                "sources": provenance,
                "settings": {
                    "operation": plan["aliases"][name],
                    "edited_weight_keys": plan["projection_keys"],
                    "rank": plan["output_rank"],
                    "matched_bf16_budget": True,
                },
                "selection_rule_sha256": sha(PLAN),
                "exporter_sha256": sha(__file__),
                "sample_tokens": 0,
                "sample_forward_passes": 0,
                "gradient_steps": 0,
                "torch_version": str(torch.__version__),
                "batch_seconds": time.perf_counter() - started,
                "device": str(device),
                "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
                "shards": {},
            }
            for shard, keys in grouping.items():
                with safe_open(code.path / shard, framework="pt", device="cpu") as store:
                    if replacements.keys() & set(keys):
                        block = {
                            key: replacements[key][name] if key in replacements else store.get_tensor(key)
                            for key in keys
                        }
                        _serialize(folder, shard, block, record)
                    else:
                        path = folder / shard
                        if not path.is_symlink():
                            path.symlink_to((code.path / shard).resolve())
                        record["shards"][shard] = provenance["code"]["weights"][shard]
                        for key in keys:
                            tensor = store.get_tensor(key)
                            record["index"]["weight_map"][key] = shard
                            record["index"]["metadata"]["total_parameters"] += tensor.numel()
                            record["index"]["metadata"]["total_size"] += (
                                tensor.numel() * tensor.element_size()
                            )
            finalize(name, code, folder, {"results": str(REPORTS)}, record)
            print("sealed", name, flush=True)


def collect(plan, name, device):
    verify_lock(plan)
    if name not in plan["candidates"]:
        raise ValueError(f"unregistered output-side candidate: {name}")
    checkpoint = ARTIFACTS / name
    verify(PLAN, read_json(checkpoint / "fusion.json")["selection_rule_sha256"])
    link = ROOT / "artifacts/f" / name
    if not link.is_symlink():
        link.symlink_to(checkpoint, target_is_directory=True)
    if link.resolve() != checkpoint.resolve():
        raise ValueError(f"unexpected anchor checkpoint {link}")
    cfg = read_json(DIRECT_CONFIG)
    runner = pinned_runner()
    rows, split = runner.dataset_split(cfg["dataset"])
    with decoder_layer_rope():
        with chdir(ROOT):
            generate_code(name, "diag", device, 24)
        runner.run(name, device, rows, split, cfg, DIRECT_CONFIG, ROOT / "ifeval", artifact=checkpoint)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "export", "run"))
    p.add_argument("model", nargs="?")
    p.add_argument("--device", default="cuda:5")
    args = p.parse_args()
    plan = read_json(PLAN)
    if args.action == "freeze":
        freeze(plan)
    elif args.action == "export":
        export(plan, args.device)
    else:
        collect(plan, args.model, args.device)


if __name__ == "__main__":
    main()
