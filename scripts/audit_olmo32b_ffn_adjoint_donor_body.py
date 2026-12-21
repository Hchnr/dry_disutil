"""Independently verify structured FFN deletions and existing-column writebacks."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint
import olmo32b_ffn_adjoint_donor_body as trial


def audit_layer(parent, candidate, index, update, folded):
    prefix = f"model.layers.{index}.mlp"
    keys = [f"{prefix}.{name}_proj.weight" for name in ("gate", "up", "down")]
    gate, up, down = (parent.tensor(key) for key in keys)
    original_width = len(gate)
    cut, donors = (torch.tensor(update[key]) for key in ("cut", "donor"))
    if len(cut.unique()) != len(cut) or torch.isin(donors, cut).any():
        raise ValueError("The frozen compact mask or retained donor indices are invalid")
    kept = torch.ones(original_width, dtype=torch.bool)
    kept[cut] = False
    indices = kept.nonzero().flatten()
    g, u, d = (candidate.tensor(key) for key in keys)
    if not exact(gate[indices], g) or not exact(up[indices], u) or d.shape != (trial.WIDTH, len(indices)):
        raise ValueError("An original gate, up, or down projection shape was altered outside the intended removal")
    if not folded:
        if not exact(down[:, indices], d):
            raise ValueError("The direct deletion control changed a retained teacher column")
        return 0
    places = torch.searchsorted(indices, donors.unique())
    stable = torch.ones(len(indices), dtype=torch.bool)
    stable[places] = False
    if not exact(down[:, indices[stable]], d[:, stable]):
        raise ValueError("The folded native artifact rewrote an unregistered down column")
    before = down[:, indices[places]].float()
    adjusted = d[:, places].float()
    delta = (adjusted - before).norm(dim=0) / before.norm(dim=0).clamp_min(1e-18)
    if not delta.isfinite().all() or not delta.le(trial.MAX_COLUMN_CHANGE + .006).all():
        raise ValueError("A physical folded donor exceeds the declared cap including BF16 rounding")
    return int((delta > 0).sum())


def run():
    root = trial.REPORT
    latest = root / "construction.json"
    selected = root / "frozen_physical_selection.json"
    receipt = trial.base.read(latest)
    if (receipt["protocol_sha256"] != trial.shared.sha256(root / "protocol.json")
            or receipt["frozen_selection_sha256"] != trial.shared.sha256(selected)):
        raise ValueError("The native body is not linked to its sole frozen FIT selection")
    changes = trial.base.read(selected)["layers"]
    groups = [sum(len(row["cut"]) for i, row in changes.items() if int(i)//8 == group)
              for group in range(len(trial.DEPTH_PACKETS))]
    if groups != [n * trial.PACKET for n in trial.DEPTH_PACKETS]:
        raise ValueError("Depth-stratified physical removal counts differ")
    variants = {}
    with ExitStack() as sources:
        parent = verified_checkpoint(trial.PARENT, sources)
        count = parent.parameter_count()
        actual_head = parent.index["lm_head.weight"]
        shards = set(parent.index.values())
        parent_bytes = sum((trial.PARENT / s).stat().st_size for s in shards)
        for role in trial.ROLES:
            package = trial.OUT / role
            meta = receipt["roles"][role]
            if (trial.shared.sha256(package / trial.prior.MANIFEST) != meta["manifest_sha256"]
                    or not (package / actual_head).samefile(trial.PARENT / actual_head)
                    or not (package / trial.first.LAYOUT).samefile(trial.PARENT / trial.first.LAYOUT)):
                raise ValueError("The old output head/shape layout or saved physical body changed")
            touched = []
            with ExitStack() as loaded:
                candidate = verified_checkpoint(package, loaded)
                if candidate.parameter_count() != trial.TARGET or count - trial.TARGET != 20_643_840:
                    raise ValueError("Incorrect structured native body parameter count")
                with patch.object(trial.prior.previous, "PARENT", trial.PARENT):
                    inherited, exact_other = remaining_tensors(package, parent, candidate, meta)
                for i, row in changes.items():
                    touched.append(audit_layer(parent, candidate, int(i), row, role == trial.ROLES[0]))
                stored_bytes = sum((package / shard).stat().st_size for shard in shards)
            if (role == trial.ROLES[0]) != bool(sum(touched)):
                raise ValueError("The folded-versus-cut native intervention is missing")
            variants[role] = {
                "parameters": trial.TARGET, "physical_ffn_channels_removed": sum(groups),
                "exact_bf16_tensor_payload_bytes_saved": 2*(count-trial.TARGET),
                "actual_safetensors_file_bytes_saved": parent_bytes - stored_bytes,
                "unchanged_hardlinked_files_excluding_pin_metadata": inherited,
                "rewritten_files": len(set(meta["rewritten_shards"])),
                "untouched_tensors_checked_bitwise_in_rewritten_body_shards": exact_other,
                "changed_existing_donor_columns": sum(touched), "affected_ffn_layers": len(changes),
            }
            print(role, variants[role], flush=True)
    trial.shared.save(root / "physical_body_audit.json", {
        "construction_sha256": trial.shared.sha256(latest), "removed_by_depth_group": groups, "roles": variants,
    })


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
