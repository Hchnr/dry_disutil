"""Independently verify physical capacity and preserved logical-output support."""

from contextlib import ExitStack
from unittest.mock import patch

from safetensors.torch import load_file
import torch

from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint
import olmo32b_rank128_profiled_tail as trial


def run():
    root = trial.REPORT
    construction = root / "construction.json"
    recorded = trial.base.read(construction)
    order_path = root / "physical_group_order.json"
    protocol = root / "protocol.json"
    if (recorded["protocol_sha256"] != trial.shared.sha256(protocol)
            or recorded["group_order_sha256"] != trial.shared.sha256(order_path)):
        raise ValueError("Frozen fit or physical layout receipt changed")
    if sum(recorded["original_fit_positions"].values()) != 8188 or recorded["new_fit_tokens"] or recorded["new_train_text_scans"]:
        raise ValueError("The profiled model used new calibration data")
    groups = trial.base.read(order_path)
    order = torch.tensor(groups["original_tail_positions_by_physical_group"])
    if not order.sort().values.equal(torch.arange(trial.TAIL)):
        raise ValueError("Bad recorded physical row permutation")
    layout_old = load_file(trial.UNIFORM / trial.first.LAYOUT)["output_logical_rows"].long()
    physical_audit = {}
    with ExitStack() as old:
        ancestor = verified_checkpoint(trial.SOURCE, old)
        uniform = verified_checkpoint(trial.UNIFORM, old)
        before = uniform.parameter_count()
        boundary = uniform.tensor("lm_head.weight").size(0)
        vocab = int(boundary + trial.TAIL)
        logical_old = layout_old[:vocab]
        ancestral = layout_old[vocab:].reshape(trial.TAIL, 4)
        if before != trial.BUDGET or boundary != groups["exact_rows"]:
            raise ValueError("The uniform control budget or exact-output boundary changed")
        layout_old_tail = logical_old.argsort()[-trial.TAIL:]
        root_basis = ancestor.tensor("lm_head.basis")
        expected_basis = torch.cat((root_basis[-trial.COMMON:], root_basis[-trial.STORED_RANK:-trial.COMMON]), 0)
        old_head_size = (trial.UNIFORM / uniform.index["lm_head.weight"]).stat().st_size
        old_layout_size = (trial.UNIFORM / trial.first.LAYOUT).stat().st_size
        for role in trial.ROLES:
            path = trial.OUT / role
            if trial.shared.sha256(path / trial.prior.MANIFEST) != recorded["roles"][role]["manifest_sha256"]:
                raise ValueError("The certified candidate or its exact bytes changed")
            current_layout = load_file(path / trial.first.LAYOUT)["output_logical_rows"].long()
            logical_new = current_layout[:vocab]
            exact_rows = logical_old < boundary
            if (not logical_new[exact_rows].equal(logical_old[exact_rows])
                    or not logical_new[layout_old_tail[order]].equal(boundary+torch.arange(trial.TAIL))
                    or not current_layout[vocab:].reshape(trial.TAIL, 4).equal(ancestral[order])):
                raise ValueError("The actual layout does not encode the frozen per-group assignments")
            with ExitStack() as scope:
                candidate = verified_checkpoint(path, scope)
                count = candidate.parameter_count()
                weights = candidate.tensor("lm_head.weight")
                basis = candidate.tensor("lm_head.basis")
                coefficients = candidate.tensor("lm_head.coefficients")
                if (count != before or not exact(weights, uniform.tensor("lm_head.weight"))
                        or not exact(basis, expected_basis)
                        or not exact(candidate.tensor("lm_head.anchor_gains"),
                                     uniform.tensor("lm_head.anchor_gains")[order])
                        or coefficients.shape != (trial.TAIL, trial.ACTIVE_RANK)
                        or coefficients.dtype != torch.bfloat16 or not coefficients.isfinite().all()):
                    raise ValueError("A profiled package changed the budget or fixed anchor payloads")
                head_size = (path / candidate.index["lm_head.weight"]).stat().st_size
                layout_size = (path / trial.first.LAYOUT).stat().st_size
                if head_size != old_head_size or layout_size != old_layout_size:
                    raise ValueError("Native packed head or row-map byte budget changed")
                with patch.object(trial.prior.previous, "PARENT", trial.UNIFORM):
                    hardlinked, _ = remaining_tensors(path, uniform, candidate, {})
                physical_audit[role] = {"parameters": count, "head_shard_bytes": head_size, "layout_bytes": layout_size,
                                        "fixed_groups": trial.GROUPS, "rows_in_each_group": trial.GROUP_SIZE,
                                        "unchanged_exact_rows": boundary, "unchanged_logical_tail_support": trial.TAIL,
                                        "unchanged_hardlinked_files": hardlinked}
            print(role, physical_audit[role], flush=True)
    trial.shared.save(root / "physical_axis_audit.json", {"construction_sha256": trial.shared.sha256(construction),
                                                         "roles": physical_audit})


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
