"""Verify the native derangement against the already qualified rank-128 artifact."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint
import olmo32b_rank128_c4_deranged as trial


def assignment_integrity():
    plan = trial.base.read(trial.REPORT / "protocol.json")
    build = trial.base.read(trial.REPORT / "construction.json")
    encoded = trial.REPORT / "assignment.json"
    assignment = trial.base.read(encoded)
    windows = trial.base.read(Path(plan["matched_windows"]))
    before = [w["target"] for w in windows]
    order = assignment["instance_indices"]
    assigned = [before[i] for i in order]
    if (sorted(order) != list(range(len(windows))) or Counter(before) != Counter(assigned)
            or any(left == right for left, right in zip(before, assigned, strict=True))
            or build["assignment_sha256"] != trial.shared.sha256(encoded)
            or build["natural_fit_windows_sha256"] != trial.shared.sha256(Path(plan["matched_windows"]))
            or not build["natural_prefix_hidden_states_bit_equal"]
            or not build["matched_replay_coefficients_and_bias_bit_equal"]):
        raise ValueError("Natural assignment, input receipts, or exact replay did not verify")
    with ExitStack() as scope:
        old = verified_checkpoint(trial.MATCHED, scope)
        new = verified_checkpoint(trial.OUT / trial.ROLE, scope)
        shifts = torch.zeros(len(plan["teacher_output_tail"]), dtype=torch.bool)
        for name, old_proof, new_proof in (
                ("coefficients", "archived_matched_coefficients_sha256", "candidate_coefficients_sha256"),
                ("bias", "archived_matched_bias_sha256", "candidate_bias_sha256")):
            old_tensor, new_tensor = (bundle.tensor(f"lm_head.{name}") for bundle in (old, new))
            if trial.tensor_hash(old_tensor) != build[old_proof] or trial.tensor_hash(new_tensor) != build[new_proof]:
                raise ValueError("Native artifact factor SHA does not match its replay receipt")
            changed = old_tensor.view(torch.int16).ne(new_tensor.view(torch.int16))
            shifts |= changed if changed.ndim == 1 else changed.any(1)
    changed_ids = {item for item, changed in zip(plan["teacher_output_tail"], shifts.tolist(), strict=True) if changed}
    permitted = set(before)
    if not changed_ids or changed_ids - permitted:
        raise ValueError("A factor changed outside the existing natural supervision row support")
    trial.shared.save(trial.REPORT / "assignment_physical_audit.json", {
        "assignment_sha256": trial.shared.sha256(encoded),
        "construction_sha256": trial.shared.sha256(trial.REPORT / "construction.json"),
        "prefix_instances": len(before), "target_ids": len(permitted),
        "unchanged_assignment_instances": 0, "profile_of_per_row_counts": dict(Counter(Counter(before).values())),
        "changed_bf16_factor_row_count_vs_qualified_matched": len(changed_ids),
        "possible_changed_factor_rows": len(permitted), "changes_outside_sampled_target_ids": 0,
        "matched_and_deranged_actual_dose": plan["matched_actual_dose"],
    })
    print("Exact assigned row support verified", len(changed_ids), "out of", len(permitted), flush=True)


def physical_integrity():
    receipt_path = trial.REPORT / "construction.json"
    receipt = trial.base.read(receipt_path)["roles"][trial.ROLE]
    destination = trial.OUT / trial.ROLE
    with ExitStack() as scope:
        matched = verified_checkpoint(trial.MATCHED, scope)
        deranged = verified_checkpoint(destination, scope)
        parameters = deranged.parameter_count()
        if parameters != matched.parameter_count() or parameters != trial.conditional.PARAMETERS:
            raise ValueError("The deranged head has a different physical parameter budget")
        if trial.shared.sha256(destination / trial.MANIFEST) != receipt["manifest_sha256"]:
            raise ValueError("The sealed deranged native package changed")
        if not (trial.MATCHED / trial.first.LAYOUT).samefile(destination / trial.first.LAYOUT):
            raise ValueError("The original logical ID layout was changed")
        for name in ("weight", "basis", "anchor_gains"):
            key = f"lm_head.{name}"
            if not exact(matched.tensor(key), deranged.tensor(key)):
                raise ValueError(f"The unchanged BF16 tensor differs: {key}")
        shard = matched.index["lm_head.weight"]
        size = (destination / shard).stat().st_size
        if size != (trial.MATCHED / shard).stat().st_size:
            raise ValueError("The deranged output shard has a different physical byte count")
        for name in ("coefficients", "bias"):
            key = f"lm_head.{name}"
            factor = deranged.tensor(key)
            if factor.dtype != torch.bfloat16 or not factor.isfinite().all() or factor.shape != matched.tensor(key).shape:
                raise ValueError(f"The deranged BF16 factor has an invalid shape or value: {key}")
        with patch.object(trial.conditional.prior.previous, "PARENT", trial.MATCHED):
            files, _ = remaining_tensors(destination, matched, deranged, {})
        summary = {"parameters": parameters, "head_shard_bytes": size, "identical_hardlinked_files": files + 1,
                   "readout_rank": deranged.tensor("lm_head.basis").size(0),
                   "unchanged_exact_output_rows": deranged.tensor("lm_head.weight").size(0)}
    trial.shared.save(trial.REPORT / "physical_axis_audit.json", {
        "construction_sha256": trial.shared.sha256(receipt_path), "roles": {trial.ROLE: summary},
    })
    print("Matched budget and unchanged physical tensors verified", summary, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(5)
    physical_integrity()
    assignment_integrity()
