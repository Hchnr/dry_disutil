"""Verify that conditional rank-128 protection changes only persisted BF16 factors."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint
import olmo32b_rank128_conditional_tail as trial


def run():
    root = trial.REPORT
    receipt = trial.base.read(root / "construction.json")
    if (receipt["protocol_sha256"] != trial.shared.sha256(root / "protocol.json")
            or receipt["natural_fit_windows_sha256"] != trial.shared.sha256(root / "natural_fit_windows.json")):
        raise ValueError("The construction or fit receipts changed")
    output = {}
    with ExitStack() as sources:
        control = verified_checkpoint(trial.CONTROL, sources)
        count = control.parameter_count()
        output_key = "lm_head.weight"
        shard = control.index[output_key]
        if count != trial.PARAMETERS:
            raise ValueError("Control has a different physical count")
        for role in trial.ROLES:
            path = trial.OUT / role
            manifest = path / trial.prior.MANIFEST
            if receipt["roles"][role]["manifest_sha256"] != trial.shared.sha256(manifest):
                raise ValueError("The audited native rank-128 candidate changed")
            with ExitStack() as candidate_sources:
                candidate = verified_checkpoint(path, candidate_sources)
                if (candidate.parameter_count() != count
                        or (trial.CONTROL / shard).stat().st_size != (path / shard).stat().st_size
                        or not (trial.CONTROL / trial.first.LAYOUT).samefile(path / trial.first.LAYOUT)):
                    raise ValueError("The physical budget or original logical layout changed")
                with patch.object(trial.prior.previous, "PARENT", trial.CONTROL):
                    hardlinked, _ = remaining_tensors(path, control, candidate, {})
                for name in ("weight", "basis", "anchor_gains"):
                    key = f"lm_head.{name}"
                    if not exact(candidate.tensor(key), control.tensor(key)):
                        raise ValueError(f"Unexpected modification to {key}")
                if set(candidate.shards[shard].keys()) != {f"lm_head.{k}" for k in
                                                         ("weight", "basis", "anchor_gains", "coefficients", "bias")}:
                    raise ValueError("Unexpected collateral tensors in the rewritten shard")
                old_coef, new_coef = (x.tensor("lm_head.coefficients") for x in (control, candidate))
                old_bias, new_bias = (x.tensor("lm_head.bias") for x in (control, candidate))
                coefficient_changes = new_coef.view(torch.int16).ne(old_coef.view(torch.int16)).any(dim=1)
                bias_changes = new_bias.view(torch.int16).ne(old_bias.view(torch.int16))
                rows = int((coefficient_changes | bias_changes).sum())
                if (new_coef.dtype != torch.bfloat16 or new_bias.dtype != torch.bfloat16
                        or not new_coef.isfinite().all() or not new_bias.isfinite().all()
                        or not 0 < rows <= receipt["roles"][role]["protected_rows"]):
                    raise ValueError("A non-finite, unchanged, or unsupported factor update occurred")
                output[role] = {"parameters": count, "readout_rank": old_coef.size(-1), "head_shard_bytes": (path / shard).stat().st_size,
                                "identical_hardlinked_files": hardlinked + 1, "unchanged_exact_output_rows": candidate.tensor(output_key).size(0),
                                "coefficient_rows_changed": int(coefficient_changes.sum()), "bias_rows_changed": int(bias_changes.sum()),
                                "total_rows_changed": rows}
                print(role, output[role], flush=True)
    trial.shared.save(root / "physical_axis_audit.json", {
        "construction_sha256": trial.shared.sha256(root / "construction.json"), "roles": output,
    })


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
