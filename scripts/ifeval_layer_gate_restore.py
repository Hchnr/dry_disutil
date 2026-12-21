"""Restore Code SwiGLU gates in the frozen natural-entry graft with no new examples."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from drydistill.fusion_export import Weights
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_layer_natural_entry as natural
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import REPORTS, sha, verify, write_json

STEM = "ifeval_layer_gate_restore"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
ENERGY = REPORTS / f"{STEM}_energy.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_gate_restore")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_gate_restore")


def effective_plan(settings):
    verify(natural.PLAN, settings["natural_plan_sha256"])
    prior_settings = read_json(natural.PLAN)
    prior, _, _ = natural.verify_feasibility(prior_settings)
    anchor = settings["anchor_checkpoint"]
    if (
        anchor != prior_settings["candidate"]
        or settings["restored_suffix"] != "mlp.gate_proj.weight"
        or settings["calibration_input_tokens"] != 0
    ):
        raise ValueError("gate restoration must use the sealed natural-entry model and no calibration")
    for path, field in (
        (natural.DECISION, "natural_decision_sha256"),
        (natural.FIT, "natural_fit_sha256"),
        (natural.ARTIFACTS / anchor / "fusion.json", "natural_manifest_sha256"),
        (natural.ROOT / "results/generation" / anchor / "diag.jsonl", "natural_coding_sha256"),
        (natural.ROOT / "ifeval" / anchor / "rows.jsonl", "natural_ifeval_sha256"),
    ):
        verify(path, settings[field])
    return {**prior, "candidates": [settings["candidate"]], "diagnostic_control": anchor}, prior[
        "diagnostic_control"
    ]


def gate_keys(settings, plan):
    return [f"model.layers.{layer}.{settings['restored_suffix']}" for layer in plan["layers_zero_based"]]


def verify_lock(settings):
    plan, attention = effective_plan(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(natural.LOCK, lock["natural_lock_sha256"])
    if lock["restore_gate_tensors"] != gate_keys(settings, plan):
        raise ValueError("frozen gate restoration tensor list has changed")
    return plan, attention, lock


def freeze(settings):
    plan, attention = effective_plan(settings)
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for reference in (settings["anchor_checkpoint"], attention, plan["whole_layer_reference"]):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / reference, natural.ROOT / path / reference)
        branch.bind_path(ARTIFACTS / reference, natural.ARTIFACTS / reference)
    if LOCK.exists():
        verify_lock(settings)
        return
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "natural_lock_sha256": sha(natural.LOCK),
            "restore_gate_tensors": gate_keys(settings, plan),
            "calibration_input_tokens": 0,
        },
    )


def exact_tensor_bytes(base, source, keys):
    import torch

    replacements, details = {}, {}
    for key in keys:
        original, restored = (weights.tensor(key, "cpu") for weights in (base, source))
        if (
            original.dtype != torch.bfloat16
            or restored.dtype != original.dtype
            or original.shape != restored.shape
        ):
            raise ValueError(f"invalid transplanted BF16 tensor: {key}")
        physical = restored.float() - original.float()
        details[key] = {
            "parameters": physical.numel(),
            "changed": int(physical.ne(0).sum()),
            "bf16_squared_displacement": float(physical.square().sum(dtype=torch.float64)),
        }
        replacements[key] = restored
    return replacements, details


def export(settings):
    plan, _, lock = verify_lock(settings)
    code, donor = sources(plan)
    for source in (code, donor):
        verify(source.path / "source.json", read_json(branch.LOCK)["teacher_manifests"][str(source.path)])
    anchor = Weights(natural.ARTIFACTS / settings["anchor_checkpoint"])
    if code.mapping != anchor.mapping:
        raise ValueError("natural-entry checkpoint drifted from the original shard layout")
    replacements, details = exact_tensor_bytes(anchor, code, lock["restore_gate_tensors"])
    report = {
        "lock_sha256": sha(LOCK),
        "calibration_input_tokens": 0,
        "actual_bf16_squared_displacement_from_natural_entry": sum(
            row["bf16_squared_displacement"] for row in details.values()
        ),
        "tensors": details,
    }
    if ENERGY.exists() and read_json(ENERGY) != report:
        raise ValueError("recomputed exact gate restoration differs from the seal")
    write_json(ENERGY, report)
    branch.write_checkpoint(
        settings["candidate"],
        code,
        donor,
        replacements,
        report,
        experiment=(PLAN, ARTIFACTS, ENERGY),
        checkpoint_base=anchor,
    )


def verify_exact_checkpoint(folder, anchor, source, target, energy_path):
    import torch
    from safetensors import safe_open

    manifest = read_json(folder / "fusion.json")
    verify(energy_path, manifest["branch_energy_sha256"])
    retained, restored, params = 0, 0, 0
    for shard in sorted(set(anchor.mapping.values())):
        with (
            safe_open(folder / shard, framework="pt", device="cpu") as output,
            safe_open(anchor.path / shard, framework="pt", device="cpu") as previous,
        ):
            keys = output.keys()
            if keys != previous.keys():
                raise ValueError(f"saved shard layout changed: {shard}")
            for key in keys:
                actual = output.get_tensor(key)
                expected = source.tensor(key, "cpu") if key in target else previous.get_tensor(key)
                params += actual.numel()
                if actual.dtype != torch.bfloat16 or not torch.equal(
                    actual.view(torch.uint8), expected.view(torch.uint8)
                ):
                    raise ValueError(f"unexpected physical BF16 weight in {key}")
                restored += int(key in target)
                retained += int(key not in target)
    if restored != len(target) or params != manifest["total_parameters"]:
        raise ValueError("exact transplant changed the tensor inventory")
    return restored, retained, params


def audit(settings):
    plan, _, lock = verify_lock(settings)
    code, _ = sources(plan)
    anchor = Weights(natural.ARTIFACTS / settings["anchor_checkpoint"])
    restored, retained, params = verify_exact_checkpoint(
        ARTIFACTS / settings["candidate"], anchor, code, set(lock["restore_gate_tensors"]), ENERGY
    )
    result = {
        "restored_code_gate_tensors": restored,
        "weight_tensors_byte_identical_to_natural_entry": retained,
        "parameters": params,
    }
    write_json(REPORTS / f"{STEM}_tensor_audit.json", result)
    print(result, flush=True)


def compare_coding_mechanisms(baseline, candidate, workspace, report_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(read_json(Path("configs/generation.json"))["tokenizer"])
    rows = {}
    for name in (baseline, candidate):
        path = workspace / "results/generation" / name / "diag.jsonl"
        verify(path, read_json(path.with_name("diag.done.json"))["sha256"])
        rows[name] = {row["id"]: row for line in path.read_text().splitlines() if (row := json.loads(line))}
    if rows[baseline].keys() != rows[candidate].keys():
        raise ValueError("diagnostic task IDs must pair across the gate edit")
    mbpp = [key for key, row in rows[baseline].items() if row["task"] == "mbpp_diag"]
    changes = []
    for key in mbpp:
        old, new = (rows[name][key] for name in (baseline, candidate))
        if old["verdict"] == new["verdict"]:
            continue
        detail = [
            {
                "verdict": row["verdict"],
                "finish": row["finish"],
                "generated_tokens": row["tokens"],
                "defines_function": bool(re.search(r"(?m)^def ", row["text"])),
                "generated_example_comment_markers": row["text"].count("# Example"),
            }
            for row in (old, new)
        ]
        changes.append({"id": key, "baseline": detail[0], "candidate": detail[1]})
    write_json(
        report_path,
        {
            "gsm_first_token_of_retokenized_generated_text": {
                name: dict(
                    Counter(
                        tokenizer.decode(tokenizer.encode(row["text"], add_special_tokens=False).ids[:1])
                        for row in values.values()
                        if row["task"] == "gsm_diag"
                    )
                )
                for name, values in rows.items()
            },
            "mbpp_executable_verdicts": {
                name: dict(Counter(values[key]["verdict"] for key in mbpp)) for name, values in rows.items()
            },
            "mbpp_exact_text_matches": sum(
                rows[baseline][key]["text"] == rows[candidate][key]["text"] for key in mbpp
            ),
            "mbpp_changed_verdicts": changes,
        },
    )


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
        plan, attention, _ = verify_lock(settings)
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
                attention,
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                comparison=settings["anchor_checkpoint"],
            )
            compare_coding_mechanisms(
                settings["anchor_checkpoint"], settings["candidate"], ROOT, REPORTS / f"{STEM}_mechanisms.json"
            )


if __name__ == "__main__":
    main()
