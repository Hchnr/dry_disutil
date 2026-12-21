"""Evaluate one frozen intermediate between the attention and whole-layer IF grafts."""

import argparse
from pathlib import Path

from scripts import ifeval_layer_branch_graft as branch
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import REPORTS, sha, verify, write_json

PLAN = Path("configs/ifeval_layer_intermediate.json")
LOCK = REPORTS / "ifeval_layer_intermediate_lock.json"
ENERGY = REPORTS / "ifeval_layer_intermediate_energy.json"
DECISION = REPORTS / "ifeval_layer_intermediate_decision.json"
ROOT = Path("results/ifeval_fusion/layer_intermediate")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_intermediate")


def effective_plan(settings):
    verify(branch.PLAN, settings["branch_plan_sha256"])
    prior = read_json(branch.PLAN)
    branch.verify_lock(prior)
    model = settings["attention_reference"]
    for path, field in (
        (branch.DECISION, "branch_decision_sha256"),
        (branch.ENERGY, "branch_energy_sha256"),
        (branch.ARTIFACTS / model / "fusion.json", "attention_manifest_sha256"),
        (branch.ROOT / "results/generation" / model / "diag.jsonl", "attention_coding_sha256"),
        (branch.ROOT / "ifeval" / model / "rows.jsonl", "attention_instruction_sha256"),
    ):
        verify(path, settings[field])
    if (
        settings["input_calibration_tokens"] != 0
        or not 0 < settings["ffn_fraction_of_full_bf16_squared_displacement"] < 1
    ):
        raise ValueError("intermediate construction requires one fixed FFN fraction and zero calibration")
    return {**prior, "candidates": [settings["candidate"]], "diagnostic_control": model}


def verify_lock(settings):
    plan = effective_plan(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(branch.LOCK, lock["prior_branch_lock_sha256"])
    return plan


def freeze(settings):
    plan = effective_plan(settings)
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for ref in (settings["attention_reference"], plan["whole_layer_reference"]):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / ref, branch.ROOT / path / ref)
        branch.bind_path(ARTIFACTS / ref, branch.ARTIFACTS / ref)
    if LOCK.exists():
        verify_lock(settings)
        return
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "prior_branch_lock_sha256": sha(branch.LOCK),
            "candidate": settings["candidate"],
            "calibration_input_tokens": 0,
            "ffn_fraction_of_full_bf16_squared_displacement": settings[
                "ffn_fraction_of_full_bf16_squared_displacement"
            ],
        },
    )


def export(settings, device):
    import torch

    plan = verify_lock(settings)
    code, donor = sources(plan)
    branch_lock = read_json(branch.LOCK)
    previous = read_json(branch.ENERGY)
    for source in (code, donor):
        verify(source.path / "source.json", branch_lock["teacher_manifests"][str(source.path)])
    keys = branch.tensor_keys(code, plan["layers_zero_based"])
    if keys != branch_lock["tensors_by_branch"]:
        raise ValueError("intermediate branch keys differ from the sealed ablation")
    records = {}
    with torch.inference_mode():
        ffn_values = branch.load_values(code, donor, keys["ffn"], device)
        ffn_full = branch.displacement(ffn_values, 1.0)
        full_reference = previous["candidates"]["code-if-graft-ffn"]["full_donor_bf16_squared_displacement"]
        if abs(ffn_full / full_reference - 1) > 1e-9:
            raise ValueError("IF FFN magnitude differs from the sealed comparison")
        target = ffn_full * settings["ffn_fraction_of_full_bf16_squared_displacement"]
        lo, hi, e_lo, e_hi = branch.bracket_scalar(
            ffn_values, target, ffn_full, plan["scalar_binary_iterations"]
        )
        fraction = (target - e_lo) / (e_hi - e_lo) if e_hi != e_lo else 0.0
        replacements = {key: donor.tensor(key, "cpu") for key in keys["attention"]}
        for index, (key, (reference, teacher, change)) in enumerate(ffn_values.items()):
            stored, available, used = branch.fill_bf16_boundary(
                reference, teacher, change, (lo, hi), fraction, plan["bf16_boundary_seed"] + index
            )
            replacements[key] = stored.cpu()
            delta = stored.float() - reference
            records[key] = {
                "changed": int(delta.ne(0).sum()),
                "bf16_squared_displacement": float(delta.square().sum(dtype=torch.float64)),
                "bf16_boundary_coordinates": available,
                "bf16_upper_boundary_choices": used,
            }
    actual = sum(row["bf16_squared_displacement"] for row in records.values())
    if abs(actual / target - 1) > plan["relative_bf16_energy_tolerance"]:
        raise ValueError(f"could not attain the registered 25% physical FFN budget: {actual} versus {target}")
    attention_energy = previous["candidates"][settings["attention_reference"]][
        "actual_bf16_squared_displacement"
    ]
    report = {
        "lock_sha256": sha(LOCK),
        "candidate": settings["candidate"],
        "calibration_input_tokens": 0,
        "attention_bf16_squared_displacement": attention_energy,
        "full_ffn_bf16_squared_displacement": ffn_full,
        "target_ffn_bf16_squared_displacement": target,
        "actual_ffn_bf16_squared_displacement": actual,
        "total_bf16_squared_displacement": attention_energy + actual,
        "lower_ffn_scalar": lo,
        "upper_ffn_scalar": hi,
        "lower_ffn_bf16_squared_displacement": e_lo,
        "upper_ffn_bf16_squared_displacement": e_hi,
        "fraction_of_boundary_energy_chosen": fraction,
        "ffn_tensors": records,
    }
    if ENERGY.exists() and read_json(ENERGY) != report:
        raise ValueError("recomputed intermediate changes differ from the sealed weight measurements")
    write_json(ENERGY, report)
    branch.write_checkpoint(
        settings["candidate"], code, donor, replacements, report, experiment=(PLAN, ARTIFACTS, ENERGY)
    )
    print("FFN physical target and stored:", target, actual, "step bracket:", lo, hi, flush=True)


def audit_against_attention(plan, candidate, prior_attention, energy_path, audit_path, ffn):
    import torch
    from safetensors import safe_open

    code, donor = sources(plan)
    report = read_json(energy_path)
    manifest = read_json(candidate / "fusion.json")
    verify(energy_path, manifest["branch_energy_sha256"])
    if ffn != report["ffn_tensors"].keys():
        raise ValueError("audited tensors differ from the registered and exported FFN weights")
    exact, edited, parameters, observed = 0, 0, 0, 0.0
    for shard in sorted(set(code.mapping.values())):
        with (
            safe_open(candidate / shard, framework="pt", device="cpu") as output,
            safe_open(prior_attention / shard, framework="pt", device="cpu") as source,
        ):
            keys = output.keys()
            if keys != source.keys():
                raise ValueError(f"intermediate changed sharding: {shard}")
            for key in keys:
                actual, prior = output.get_tensor(key), source.get_tensor(key)
                parameters += actual.numel()
                if key not in ffn:
                    if not torch.equal(actual.view(torch.uint8), prior.view(torch.uint8)):
                        raise ValueError(f"non-FFN tensor differs from the attention anchor: {key}")
                    exact += 1
                    continue
                original = prior.float()
                teacher = donor.tensor(key, "cpu")
                direction = teacher.float() - original
                lower, upper = (
                    branch.rounded_transfer(original, teacher, direction, report[field])
                    for field in ("lower_ffn_scalar", "upper_ffn_scalar")
                )
                if not ((actual == lower) | (actual == upper)).all():
                    raise ValueError(f"intermediate FFN changed outside its two frozen endpoints: {key}")
                observed += float((actual.float() - original).square().sum(dtype=torch.float64))
                edited += 1
    if (
        edited != len(ffn)
        or parameters != manifest["total_parameters"]
        or abs(observed / report["actual_ffn_bf16_squared_displacement"] - 1) > 1e-9
    ):
        raise ValueError("intermediate physical weight audit disagrees with export")
    result = {
        "tensors_unchanged_from_attention_checkpoint": exact,
        "ffn_tensors_audited": edited,
        "parameters": parameters,
        "actual_ffn_bf16_squared_displacement": observed,
    }
    write_json(audit_path, result)
    print(result, flush=True)


def audit(settings):
    plan = verify_lock(settings)
    code, _ = sources(plan)
    ffn = set(branch.tensor_keys(code, plan["layers_zero_based"])["ffn"])
    audit_against_attention(
        plan,
        ARTIFACTS / settings["candidate"],
        branch.ARTIFACTS / settings["attention_reference"],
        ENERGY,
        REPORTS / "ifeval_layer_intermediate_tensor_audit.json",
        ffn,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "audit", "run"))
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument(
        "--cohort", choices=("diagnostic", "formal-generation", "holdout-ifeval"), default="diagnostic"
    )
    args = parser.parse_args()
    settings = read_json(PLAN)
    if args.action == "freeze":
        freeze(settings)
    elif args.action == "export":
        export(settings, args.device)
    elif args.action == "audit":
        audit(settings)
    else:
        plan = verify_lock(settings)
        branch.run_verified(
            plan,
            settings["candidate"],
            args.device,
            args.cohort,
            experiment=(PLAN, ENERGY, ARTIFACTS, ROOT, DECISION),
        )


if __name__ == "__main__":
    main()
