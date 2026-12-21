"""Isolate the IF post-FFN RMSNorm gains on the frozen IF-attention anchor."""

import argparse
from pathlib import Path

from drydistill.fusion_export import Weights
from scripts import ifeval_layer_branch_graft as branch
from scripts.ifeval_layer_gate_restore import compare_coding_mechanisms, exact_tensor_bytes, verify_exact_checkpoint
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import REPORTS, sha, verify, write_json

STEM = "ifeval_layer_ffn_norm_only"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
ENERGY = REPORTS / f"{STEM}_energy.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_ffn_norm_only")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_ffn_norm_only")


def effective_plan(settings):
    verify(branch.PLAN, settings["branch_plan_sha256"])
    prior = read_json(branch.PLAN)
    branch.verify_lock(prior)
    anchor = settings["attention_anchor"]
    if (
        anchor != prior["candidates"][0]
        or settings["donor_suffix"] != "post_feedforward_layernorm.weight"
        or settings["calibration_input_tokens"] != 0
    ):
        raise ValueError("the candidate must use only the registered IF post-FFN normalization gains")
    for path, field in (
        (branch.DECISION, "branch_decision_sha256"),
        (branch.ENERGY, "branch_energy_sha256"),
        (branch.ARTIFACTS / anchor / "fusion.json", "attention_manifest_sha256"),
        (branch.ROOT / "results/generation" / anchor / "diag.jsonl", "attention_coding_sha256"),
        (branch.ROOT / "ifeval" / anchor / "rows.jsonl", "attention_ifeval_sha256"),
    ):
        verify(path, settings[field])
    return {**prior, "candidates": [settings["candidate"]], "diagnostic_control": anchor}


def norm_keys(settings, plan):
    return [f"model.layers.{layer}.{settings['donor_suffix']}" for layer in plan["layers_zero_based"]]


def verify_lock(settings):
    plan = effective_plan(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(branch.LOCK, lock["branch_lock_sha256"])
    if lock["restored_if_norm_tensors"] != norm_keys(settings, plan):
        raise ValueError("registered normalization scope changed")
    return plan, lock


def freeze(settings):
    plan = effective_plan(settings)
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for name in (settings["attention_anchor"], plan["whole_layer_reference"]):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / name, branch.ROOT / path / name)
        branch.bind_path(ARTIFACTS / name, branch.ARTIFACTS / name)
    if LOCK.exists():
        verify_lock(settings)
        return
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "branch_lock_sha256": sha(branch.LOCK),
            "calibration_input_tokens": 0,
            "restored_if_norm_tensors": norm_keys(settings, plan),
        },
    )


def export(settings):
    plan, lock = verify_lock(settings)
    code, donor = sources(plan)
    anchor = Weights(branch.ARTIFACTS / settings["attention_anchor"])
    manifest_digests = read_json(branch.LOCK)["teacher_manifests"]
    for source in (code, donor):
        verify(source.path / "source.json", manifest_digests[str(source.path)])
    replacements, details = exact_tensor_bytes(anchor, donor, lock["restored_if_norm_tensors"])
    measurements = {
        "lock_sha256": sha(LOCK),
        "calibration_input_tokens": 0,
        "actual_bf16_squared_displacement": sum(row["bf16_squared_displacement"] for row in details.values()),
        "tensors": details,
    }
    if ENERGY.exists() and read_json(ENERGY) != measurements:
        raise ValueError("saved measurements differ from the exact IF gains")
    write_json(ENERGY, measurements)
    branch.write_checkpoint(
        settings["candidate"],
        code,
        donor,
        replacements,
        measurements,
        experiment=(PLAN, ARTIFACTS, ENERGY),
        checkpoint_base=anchor,
    )


def audit(settings):
    plan, lock = verify_lock(settings)
    _, donor = sources(plan)
    anchor = Weights(branch.ARTIFACTS / settings["attention_anchor"])
    moved, unchanged, parameters = verify_exact_checkpoint(
        ARTIFACTS / settings["candidate"], anchor, donor, set(lock["restored_if_norm_tensors"]), ENERGY
    )
    result = {
        "ffn_norm_tensors_byte_equal_to_if": moved,
        "tensors_byte_equal_to_attention_anchor": unchanged,
        "parameters": parameters,
    }
    write_json(REPORTS / f"{STEM}_tensor_audit.json", result)
    print(result, flush=True)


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
        export(settings)
    elif args.action == "audit":
        audit(settings)
    else:
        plan, _ = verify_lock(settings)
        if args.action == "run":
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
                settings["attention_anchor"],
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
            )
            compare_coding_mechanisms(
                settings["attention_anchor"], settings["candidate"], ROOT, REPORTS / f"{STEM}_mechanisms.json"
            )


if __name__ == "__main__":
    main()
