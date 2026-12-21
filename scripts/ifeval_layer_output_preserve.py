"""Preserve Code's FFN feature generators while replacing its FFN output map."""

import argparse
from pathlib import Path

from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_layer_intermediate as intermediate
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import REPORTS, sha, verify, write_json

STEM = "ifeval_layer_output_preserve"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
ENERGY = REPORTS / f"{STEM}_energy.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_output_preserve")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_output_preserve")


def effective_plan(settings):
    verify(intermediate.PLAN, settings["intermediate_plan_sha256"])
    prior_settings = read_json(intermediate.PLAN)
    prior = intermediate.verify_lock(prior_settings)
    control = settings["matched_reference"]
    if (
        control != prior_settings["candidate"]
        or settings["input_calibration_tokens"] != 0
        or settings["ffn_suffixes"] != ["mlp.down_proj.weight", "post_feedforward_layernorm.weight"]
    ):
        raise ValueError("the output-only test must use the sealed zero-data baseline and FFN output modules")
    for path, field in (
        (intermediate.DECISION, "intermediate_gate_sha256"),
        (intermediate.ENERGY, "intermediate_energy_sha256"),
        (intermediate.ARTIFACTS / control / "fusion.json", "matched_model_manifest_sha256"),
        (intermediate.ROOT / "results/generation" / control / "diag.jsonl", "matched_coding_sha256"),
        (intermediate.ROOT / "ifeval" / control / "rows.jsonl", "matched_ifeval_sha256"),
    ):
        verify(path, settings[field])
    return {**prior, "candidates": [settings["candidate"]], "diagnostic_control": control}, prior_settings


def selected_keys(settings, plan):
    return [
        f"model.layers.{layer}.{suffix}"
        for layer in plan["layers_zero_based"]
        for suffix in settings["ffn_suffixes"]
    ]


def verify_lock(settings):
    plan, prior = effective_plan(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(intermediate.LOCK, lock["intermediate_lock_sha256"])
    if lock["edited_ffn_tensors"] != selected_keys(settings, plan):
        raise ValueError("the FFN output tensor list changed after freezing")
    return plan, prior


def freeze(settings):
    plan, prior = effective_plan(settings)
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for reference in (
        prior["attention_reference"],
        plan["whole_layer_reference"],
        settings["matched_reference"],
    ):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / reference, intermediate.ROOT / path / reference)
        branch.bind_path(ARTIFACTS / reference, intermediate.ARTIFACTS / reference)
    if LOCK.exists():
        verify_lock(settings)
        return
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "intermediate_lock_sha256": sha(intermediate.LOCK),
            "candidate": settings["candidate"],
            "calibration_input_tokens": 0,
            "edited_ffn_tensors": selected_keys(settings, plan),
            "matched_ffn_bf16_squared_displacement": read_json(intermediate.ENERGY)[
                "actual_ffn_bf16_squared_displacement"
            ],
        },
    )


def export(settings, device):
    import torch

    plan, prior = verify_lock(settings)
    lock = read_json(LOCK)
    code, donor = sources(plan)
    baseline = read_json(intermediate.ENERGY)
    branch_lock = read_json(branch.LOCK)
    targeted = lock["edited_ffn_tensors"]
    if not set(targeted) <= set(branch_lock["tensors_by_branch"]["ffn"]):
        raise ValueError("output-only perturbation includes a tensor outside the registered FFN branches")
    for source in (code, donor):
        verify(source.path / "source.json", branch_lock["teacher_manifests"][str(source.path)])
    target = lock["matched_ffn_bf16_squared_displacement"]
    records = {}
    with torch.inference_mode():
        values = branch.load_values(code, donor, targeted, device)
        full = branch.displacement(values, 1.0)
        if not 0 < target <= full:
            raise ValueError(
                f"donor output tensors cannot supply the registered BF16 budget: {target} vs {full}"
            )
        lo, hi, e_lo, e_hi = branch.bracket_scalar(values, target, full, plan["scalar_binary_iterations"])
        fraction = (target - e_lo) / (e_hi - e_lo) if e_hi != e_lo else 0.0
        replacements = {
            key: donor.tensor(key, "cpu") for key in branch_lock["tensors_by_branch"]["attention"]
        }
        for index, (key, (reference, teacher, change)) in enumerate(values.items()):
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
        raise ValueError(f"output-only candidate did not match the frozen BF16 budget: {actual} vs {target}")
    attention_energy = baseline["attention_bf16_squared_displacement"]
    report = {
        "lock_sha256": sha(LOCK),
        "candidate": settings["candidate"],
        "attention_reference": prior["attention_reference"],
        "matched_reference": settings["matched_reference"],
        "calibration_input_tokens": 0,
        "attention_bf16_squared_displacement": attention_energy,
        "full_selected_ffn_bf16_squared_displacement": full,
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
        raise ValueError("output-only physical changes differ from the sealed measurement")
    write_json(ENERGY, report)
    branch.write_checkpoint(
        settings["candidate"], code, donor, replacements, report, experiment=(PLAN, ARTIFACTS, ENERGY)
    )
    print("Matched FFN output energy", actual, "target", target, "step bracket", lo, hi, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "audit", "run", "report"))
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
    else:
        plan, prior = verify_lock(settings)
        if args.action == "audit":
            intermediate.audit_against_attention(
                plan,
                ARTIFACTS / settings["candidate"],
                branch.ARTIFACTS / prior["attention_reference"],
                ENERGY,
                REPORTS / f"{STEM}_tensor_audit.json",
                set(selected_keys(settings, plan)),
            )
        elif args.action == "run":
            branch.run_verified(
                plan,
                settings["candidate"],
                args.device,
                args.cohort,
                experiment=(PLAN, ENERGY, ARTIFACTS, ROOT, DECISION),
            )
        else:
            from scripts.report_ifeval_layer_intermediate import report

            report(
                plan,
                settings["candidate"],
                prior["attention_reference"],
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                comparison=settings["matched_reference"],
            )


if __name__ == "__main__":
    main()
