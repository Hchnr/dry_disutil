"""Independently verify all saved 32B output-only changes."""

from contextlib import ExitStack
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint
import olmo32b_rank256_risk as trial


def audit_head(path, role, parent, candidate, manifest, parent_span):
    old = load_file(trial.PARENT / trial.first.LAYOUT)["output_logical_rows"]
    new = load_file(path / trial.first.LAYOUT)["output_logical_rows"]
    vocab = manifest["vocab_size"]
    if not old.equal(new) or len(new) != vocab + 4 * trial.TAIL:
        raise ValueError("The compact-ID map or four exact anchors changed")
    for name in ("weight", "anchor_gains"):
        key = f"lm_head.{name}"
        if not exact(parent.tensor(key), candidate.tensor(key)):
            raise ValueError(f"An exact output tensor changed: {key}")
    rank = trial.RANKS[role]
    shapes = {"basis": (rank, trial.WIDTH), "coefficients": (trial.TAIL, rank), "bias": (trial.TAIL,)}
    for what, shape in shapes.items():
        value = candidate.tensor(f"lm_head.{what}")
        if tuple(value.shape) != shape or value.dtype != torch.bfloat16 or not value.isfinite().all():
            raise ValueError(f"Incorrect stored BF16 {what}")
    fixed = trial.PROTECTED if role == trial.ROLES[1] else rank
    basis = candidate.tensor("lm_head.basis")
    if not exact(parent.tensor("lm_head.basis")[-fixed:], basis[-fixed:]):
        raise ValueError("Protected nested parent BF16 axes changed")
    relative_offspan = None
    if role == trial.ROLES[1]:
        changed = basis[:-fixed].float()
        offspan = changed - (changed @ parent_span) @ parent_span.T
        relative_offspan = float((offspan.norm(dim=1) / changed.norm(dim=1)).max())
        if relative_offspan >= .005:
            raise ValueError("Reselected axes exceed BF16 rounding tolerance outside the source span")
    return {"rank": rank, "logical_ids": vocab, "tail_rows": trial.TAIL, "exact_output_rows": vocab - trial.TAIL,
            "fixed_anchors_per_tail_row": 4, "retained_bit_exact_bf16_axes": fixed,
            "max_relative_parent_offspan_after_bf16_rounding": relative_offspan}


def run():
    construction = trial.REPORT / "construction.json"
    record = trial.base.read(construction)
    if record["protocol_sha256"] != trial.shared.sha256(trial.REPORT / "protocol.json"):
        raise ValueError("Wrong frozen protocol")
    result = {}
    with ExitStack() as scope:
        parent = verified_checkpoint(trial.PARENT, scope)
        head_file = parent.index["lm_head.weight"]
        parent_count = parent.parameter_count()
        if parent_count != trial.PARENT_PARAMETERS:
            raise ValueError("Reference raw parameter count differs")
        parent_span = torch.linalg.qr(parent.tensor("lm_head.basis").float().T.contiguous(), mode="reduced").Q
        for role in trial.ROLES:
            path = trial.OUT / role
            receipt = record["roles"][role]
            if trial.shared.sha256(path / trial.MANIFEST) != receipt["manifest_sha256"]:
                raise ValueError("Wrong physical package")
            expected = {"lm_head." + key for key in ("weight", "anchor_gains", "basis", "coefficients", "bias")}
            if set(receipt["changed_tensors"]) != expected or receipt["rewritten_shards"] != [head_file]:
                raise ValueError("This physical export must rewrite only the head shard")
            manifest = trial.base.read(path / trial.MANIFEST)
            with ExitStack() as candidate_sources:
                candidate = verified_checkpoint(path, candidate_sources)
                count = candidate.parameter_count()
                if count != trial.PARAMETERS[role] or count != manifest["physical_parameters"]:
                    raise ValueError("Raw parameter count differs")
                head = audit_head(path, role, parent, candidate, manifest, parent_span)
                with patch.object(trial.previous, "PARENT", trial.PARENT):
                    files, _ = remaining_tensors(path, parent, candidate, {})
                unaffected = set(parent.shards[head_file].keys()) - expected
                if not all(exact(parent.tensor(key), candidate.tensor(key)) for key in unaffected):
                    raise ValueError("A colocated body tensor changed in the rewritten head shard")
            head_bytes = (path / head_file).stat().st_size
            parent_head_bytes = (trial.PARENT / head_file).stat().st_size
            if parent_head_bytes - head_bytes != 2 * (parent_count - count):
                raise ValueError("The physical head shard did not shrink by the removed BF16 weight bytes")
            result[role] = {"parameters": count, "savings_vs_parent": parent_count - count, "head": head,
                            "head_shard_bytes": head_bytes,
                            "head_shard_bytes_saved_vs_parent": parent_head_bytes - head_bytes,
                            "bit_exact_other_tensors_in_head_shard": len(unaffected),
                            "identical_hardlinked_files": files}
            print(role, count, result[role]["savings_vs_parent"], flush=True)
    trial.shared.save(trial.REPORT / "physical_axis_audit.json", {
        "construction_sha256": trial.shared.sha256(construction), "roles": result,
    })


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
