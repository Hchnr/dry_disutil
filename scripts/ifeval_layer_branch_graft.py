"""Isolate the attention and FFN portions of the registered eight-layer IF graft."""

import argparse
import json
from contextlib import chdir
from pathlib import Path

from drydistill.fusion_export import _serialize, finalize
from drydistill.generation import run as generate_code
from drydistill.olmo_decode import decoder_layer_rope
from scripts.ifeval_anchor_layer_rope import pinned_runner
from scripts.ifeval_layer_graft import ARTIFACTS as GRAFT_ARTIFACTS
from scripts.ifeval_layer_graft import CALIBRATION as GRAFT_CALIBRATION
from scripts.ifeval_layer_graft import GEOMETRY as GRAFT_GEOMETRY
from scripts.ifeval_layer_graft import ROOT as GRAFT_ROOT
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_output_layer_rope import verify_previous
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

PLAN = Path("configs/ifeval_layer_branch_graft.json")
LOCK = REPORTS / "ifeval_layer_branch_graft_lock.json"
ENERGY = REPORTS / "ifeval_layer_branch_graft_energy.json"
DECISION = REPORTS / "ifeval_layer_branch_graft_decision.json"
ROOT = Path("results/ifeval_fusion/layer_branch_graft")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_branch_graft")
SUFFIXES = {
    "attention": (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "post_attention_layernorm.weight",
    ),
    "ffn": (
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "post_feedforward_layernorm.weight",
    ),
}


def bind_path(link, target):
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(target.resolve(), target_is_directory=True)
    if link.resolve() != target.resolve():
        raise ValueError(f"unexpected branch-graft path: {link}")


def frozen_reference(plan):
    verify_previous(plan)
    whole = plan["whole_layer_reference"]
    files = {
        REPORTS / "ifeval_layer_graft_decision.json": plan["whole_layer_report_sha256"],
        GRAFT_GEOMETRY: plan["whole_layer_geometry_sha256"],
        GRAFT_CALIBRATION: plan["whole_layer_calibration_sha256"],
        GRAFT_ARTIFACTS / whole / "fusion.json": plan["whole_layer_manifest_sha256"],
        GRAFT_ROOT / "results/generation" / whole / "diag.jsonl": plan["whole_layer_coding_sha256"],
        GRAFT_ROOT / "ifeval" / whole / "rows.jsonl": plan["whole_layer_instruction_sha256"],
    }
    for path, checksum in files.items():
        verify(path, checksum)
    band = read_json(GRAFT_CALIBRATION)["selected_band"]
    if (
        plan["layers_zero_based"] != read_json(GRAFT_GEOMETRY)["pairs"][band]["contiguous"]
        or plan["input_calibration_tokens"] != 0
    ):
        raise ValueError("branch graft must use the sealed band with weight-only construction")


def verify_lock(plan):
    frozen_reference(plan)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    return lock


def tensor_keys(source, layers):
    prefixes = tuple(f"model.layers.{layer}." for layer in layers)
    result = {
        branch: [prefix + suffix for prefix in prefixes for suffix in suffixes]
        for branch, suffixes in SUFFIXES.items()
    }
    union = {key for keys in result.values() for key in keys}
    if union != {key for key in source.keys if key.startswith(prefixes)}:
        raise ValueError("registered branch keys do not partition the selected OLMo 3 layers")
    return result


def freeze(plan):
    frozen_reference(plan)
    full = plan["whole_layer_reference"]
    bind_path(ROOT / "configs", Path("configs"))
    bind_path(ROOT / "data", Path("data"))
    bind_path(ROOT / "results/generation" / full, GRAFT_ROOT / "results/generation" / full)
    bind_path(ROOT / "ifeval" / full, GRAFT_ROOT / "ifeval" / full)
    bind_path(ROOT / "artifacts/f" / full, GRAFT_ARTIFACTS / full)
    bind_path(ARTIFACTS / full, GRAFT_ARTIFACTS / full)
    if LOCK.exists():
        verify_lock(plan)
        return
    code, donor = sources(plan)
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "zero_calibration_input_tokens": 0,
            "teacher_manifests": {str(s.path): sha(s.path / "source.json") for s in (code, donor)},
            "tensors_by_branch": tensor_keys(code, plan["layers_zero_based"]),
        },
    )


def load_values(code, donor, keys, device):
    import torch

    values = {}
    for key in keys:
        base, target = (source.tensor(key, device) for source in (code, donor))
        if base.shape != target.shape or base.dtype != torch.bfloat16 or target.dtype != base.dtype:
            raise ValueError(f"invalid branch graft tensor: {key}")
        reference = base.float()
        values[key] = (reference, target, target.float() - reference)
    return values


def rounded_transfer(reference, teacher, direction, scalar):
    return teacher if scalar == 1 else (reference + scalar * direction).to(teacher.dtype)


def displacement(values, scale):
    import torch

    return sum(
        float(
            (rounded_transfer(reference, teacher, change, scale).float() - reference)
            .square()
            .sum(dtype=torch.float64)
        )
        for reference, teacher, change in values.values()
    )


def bracket_scalar(values, target, full, iterations):
    if full == target:
        return 1.0, 1.0, full, full
    low, high = 0.0, 1.0
    low_energy, high_energy = 0.0, full
    for _ in range(iterations):
        scale = (low + high) / 2
        energy = displacement(values, scale)
        if energy == target:
            return scale, scale, energy, energy
        if energy < target:
            low, low_energy = scale, energy
        else:
            high, high_energy = scale, energy
    return low, high, low_energy, high_energy


def fill_bf16_boundary(reference, teacher, direction, scales, fraction, seed):
    import torch

    low, high = scales
    lower = rounded_transfer(reference, teacher, direction, low)
    if low == high:
        return lower, 0, 0
    upper = rounded_transfer(reference, teacher, direction, high)
    jump = (upper.float() - reference).square() - (lower.float() - reference).square()
    jump = jump.flatten()
    changed = jump.gt(0).nonzero().flatten()
    if not len(changed):
        return lower, 0, 0
    generator = torch.Generator(device=reference.device).manual_seed(seed)
    order = torch.randperm(len(changed), generator=generator, device=reference.device)
    changed = changed[order]
    cumulative = jump[changed].cumsum(dim=0, dtype=torch.float64)
    target = fraction * float(cumulative[-1])
    edge = int(torch.searchsorted(cumulative, target).clamp(max=len(cumulative) - 1))
    previous = float(cumulative[edge - 1]) if edge else 0.0
    count = edge + int(abs(float(cumulative[edge]) - target) < abs(previous - target))
    lower.flatten()[changed[:count]] = upper.flatten()[changed[:count]]
    return lower, len(changed), count


def write_checkpoint(
    name,
    code,
    donor,
    replacements,
    measurements,
    *,
    experiment=(PLAN, ARTIFACTS, ENERGY),
    calibration_input_tokens=0,
    checkpoint_base=None,
):
    from safetensors import safe_open

    plan_path, artifacts, energy_path = experiment
    folder = artifacts / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "fusion.json"
    if manifest.exists():
        verify(energy_path, read_json(manifest)["branch_energy_sha256"])
        return
    base = code if checkpoint_base is None else checkpoint_base
    if checkpoint_base is None:
        provenance = {"code": code.provenance(), "if": donor.provenance()}
        source_shards = provenance["code"]["weights"]
    else:
        parent = read_json(base.path / "fusion.json")
        provenance, source_shards = parent["sources"], parent["shards"]
    record = {
        "method": name,
        "sources": provenance,
        "selection_rule_sha256": sha(plan_path),
        "branch_energy_sha256": sha(energy_path),
        "copied_or_interpolated_tensors": sorted(replacements),
        "settings": measurements,
        "calibration_input_tokens": calibration_input_tokens,
        "shards": {},
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    if checkpoint_base is not None:
        record["derived_from_manifest_sha256"] = sha(base.path / "fusion.json")
    for shard in sorted(set(base.mapping.values())):
        with safe_open(base.path / shard, framework="pt", device="cpu") as store:
            keys = store.keys()
            if replacements.keys() & set(keys):
                weights = {
                    key: replacements[key] if key in replacements else store.get_tensor(key) for key in keys
                }
                _serialize(folder, shard, weights, record)
            else:
                link = folder / shard
                if not link.is_symlink():
                    link.symlink_to((base.path / shard).resolve())
                record["shards"][shard] = source_shards[shard]
                for key in keys:
                    tensor = store.get_tensor(key)
                    record["index"]["weight_map"][key] = shard
                    record["index"]["metadata"]["total_parameters"] += tensor.numel()
                    record["index"]["metadata"]["total_size"] += tensor.numel() * tensor.element_size()
    finalize(name, base, folder, {"results": str(REPORTS)}, record)
    print("sealed", name, record["total_parameters"], flush=True)


def export(plan, device):
    import torch

    lock = verify_lock(plan)
    code, donor = sources(plan)
    for source in (code, donor):
        verify(source.path / "source.json", lock["teacher_manifests"][str(source.path)])
    replacements, results = {}, {}
    with torch.inference_mode():
        values = {
            branch: load_values(code, donor, keys, device)
            for branch, keys in lock["tensors_by_branch"].items()
        }
        full = {branch: displacement(weights, 1.0) for branch, weights in values.items()}
        previous_band = read_json(GRAFT_CALIBRATION)["selected_band"]
        previous = read_json(GRAFT_GEOMETRY)["pairs"][previous_band]["contiguous_bf16_squared_displacement"]
        if abs(sum(full.values()) / previous - 1) > 1e-9:
            raise ValueError("full branch energies do not sum to the previously measured whole-layer graft")
        matched = min(full.values())
        if matched <= 0:
            raise ValueError("at least one physical branch has no specialist delta")
        for name, (branch, tensors) in zip(plan["candidates"], values.items(), strict=True):
            lo, hi, e_lo, e_hi = bracket_scalar(
                tensors, matched, full[branch], plan["scalar_binary_iterations"]
            )
            fraction = (matched - e_lo) / (e_hi - e_lo) if e_hi != e_lo else 0.0
            replacements[name] = {}
            tensor_records = {}
            for index, (key, (reference, teacher, change)) in enumerate(tensors.items()):
                stored, available, used = fill_bf16_boundary(
                    reference, teacher, change, (lo, hi), fraction, plan["bf16_boundary_seed"] + index
                )
                delta = stored.float() - reference
                replacements[name][key] = stored.cpu()
                tensor_records[key] = {
                    "changed": int(delta.ne(0).sum()),
                    "parameters": stored.numel(),
                    "bf16_boundary_coordinates": available,
                    "bf16_upper_boundary_choices": used,
                    "bf16_squared_displacement": float(delta.square().sum(dtype=torch.float64)),
                }
            actual = sum(record["bf16_squared_displacement"] for record in tensor_records.values())
            if abs(actual / matched - 1) > plan["relative_bf16_energy_tolerance"]:
                raise ValueError(f"{branch} cannot match the frozen BF16 budget: {actual} vs {matched}")
            results[name] = {
                "branch": branch,
                "lower_scalar": lo,
                "upper_scalar": hi,
                "lower_bf16_squared_displacement": e_lo,
                "upper_bf16_squared_displacement": e_hi,
                "fraction_of_boundary_energy_chosen": fraction,
                "full_donor_bf16_squared_displacement": full[branch],
                "actual_bf16_squared_displacement": actual,
                "tensors": tensor_records,
            }
            print(name, "BF16 displacement", actual, "target", matched, "step bracket", (lo, hi), flush=True)
    report = {
        "lock_sha256": sha(LOCK),
        "budget_bf16_squared_displacement": matched,
        "full_graft_bf16_squared_displacement": sum(full.values()),
        "candidates": results,
    }
    if ENERGY.exists() and read_json(ENERGY) != report:
        raise ValueError("recomputed branch weight measurements differ from the seal")
    write_json(ENERGY, report)
    for name in plan["candidates"]:
        write_checkpoint(name, code, donor, replacements[name], results[name])


def audit(plan):
    import torch
    from safetensors import safe_open

    lock = verify_lock(plan)
    energy = read_json(ENERGY)
    code, donor = sources(plan)
    audited = {}
    for name in plan["candidates"]:
        folder = ARTIFACTS / name
        manifest = read_json(folder / "fusion.json")
        verify(ENERGY, manifest["branch_energy_sha256"])
        expected = energy["candidates"][name]
        expected_keys = set(lock["tensors_by_branch"][expected["branch"]])
        untouched, selected, parameters, observed = 0, 0, 0, 0.0
        for shard in sorted(set(code.mapping.values())):
            with (
                safe_open(folder / shard, framework="pt", device="cpu") as output,
                safe_open(code.path / shard, framework="pt", device="cpu") as anchor,
            ):
                keys = output.keys()
                if keys != anchor.keys():
                    raise ValueError(f"branch graft changed sharding: {name} {shard}")
                for key in keys:
                    actual, original = output.get_tensor(key), anchor.get_tensor(key)
                    parameters += actual.numel()
                    if key not in expected_keys:
                        if not torch.equal(actual.view(torch.uint8), original.view(torch.uint8)):
                            raise ValueError(f"unselected tensor differs from Code: {name} {key}")
                        untouched += 1
                        continue
                    teacher = donor.tensor(key, "cpu")
                    reference = original.float()
                    direction = teacher.float() - reference
                    lower, upper = (
                        rounded_transfer(reference, teacher, direction, expected[field])
                        for field in ("lower_scalar", "upper_scalar")
                    )
                    if not ((actual == lower) | (actual == upper)).all():
                        raise ValueError(f"tensor left its two frozen BF16 endpoints: {name} {key}")
                    if expected["lower_scalar"] == expected["upper_scalar"] == 1 and not torch.equal(
                        actual.view(torch.uint8), teacher.view(torch.uint8)
                    ):
                        raise ValueError(f"full branch restoration differs from its IF source: {name} {key}")
                    observed += float((actual.float() - reference).square().sum(dtype=torch.float64))
                    selected += 1
        if selected != len(expected_keys) or parameters != manifest["total_parameters"]:
            raise ValueError(f"incomplete branch audit: {name}")
        if abs(observed / expected["actual_bf16_squared_displacement"] - 1) > 1e-9:
            raise ValueError(f"saved tensors differ from the measured displacement: {name}")
        audited[name] = {
            "untouched_tensors_match_code_bytes": untouched,
            "selected_bf16_tensors_within_their_two_endpoints": selected,
            "parameters": parameters,
            "physical_bf16_squared_displacement": observed,
        }
    write_json(REPORTS / "ifeval_layer_branch_graft_tensor_audit.json", audited)
    print(audited, flush=True)


def run_verified(plan, name, device, cohort, *, experiment=(PLAN, ENERGY, ARTIFACTS, ROOT, DECISION)):
    plan_path, energy_path, artifacts, workspace, decision_path = experiment
    if name not in plan["candidates"]:
        raise ValueError(f"unregistered branch graft: {name}")
    checkpoint = artifacts / name
    manifest = read_json(checkpoint / "fusion.json")
    verify(plan_path, manifest["selection_rule_sha256"])
    verify(energy_path, manifest["branch_energy_sha256"])
    if cohort != "diagnostic":
        outcome = read_json(decision_path)
        verify(energy_path, outcome["weight_energy_sha256"])
        verify(
            decision_path.with_name(decision_path.name.replace("_decision.json", "_paired.csv")),
            outcome["diagnostic_paired_sha256"],
        )
        if name != outcome["selected_for_holdout"]:
            raise ValueError(f"no sealed decision to advance {name} to the independent cohort")
    bind_path(workspace / "artifacts/f" / name, checkpoint)
    if cohort in ("diagnostic", "formal-generation"):
        mode = "diag" if cohort == "diagnostic" else "formal"
        with decoder_layer_rope(), chdir(workspace):
            generate_code(name, mode, device, 24)
        if cohort == "formal-generation":
            return
    runner = pinned_runner()
    cfg = read_json(DIRECT_CONFIG)
    rows, split = runner.dataset_split(cfg["dataset"])
    result_root = workspace / "ifeval"
    if cohort == "holdout-ifeval":
        if len(split["holdout"]) != plan["holdout"]["ifeval_direct"]:
            raise ValueError("independent IFEval cohort size differs from the lock")
        dataset = Path(cfg["dataset"]["path"])
        records = map(json.loads, dataset.read_text().splitlines())
        by_key = {row["key"]: row for row in records}
        rows = [by_key[key] for key in split["holdout"]]
        result_root = workspace / "ifeval_holdout"
    with decoder_layer_rope():
        runner.run(
            name,
            device,
            rows,
            split,
            cfg,
            DIRECT_CONFIG,
            result_root,
            artifact=checkpoint,
            cohort="holdout" if cohort == "holdout-ifeval" else "diagnostic",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "audit", "run"))
    parser.add_argument("model", nargs="?")
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument(
        "--cohort", choices=("diagnostic", "formal-generation", "holdout-ifeval"), default="diagnostic"
    )
    args = parser.parse_args()
    plan = read_json(PLAN)
    if args.action == "freeze":
        freeze(plan)
    elif args.action == "export":
        export(plan, args.device)
    elif args.action == "audit":
        audit(plan)
    else:
        verify_lock(plan)
        run_verified(plan, args.model, args.device, args.cohort)


if __name__ == "__main__":
    main()
