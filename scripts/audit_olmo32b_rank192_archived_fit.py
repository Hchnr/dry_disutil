"""Verify the zero-new-text rank192 readouts against the common physical parent."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint
import olmo32b_rank192_archived_fit as trial


def run():
    receipt = trial.REPORT / "construction.json"
    build = trial.base.read(receipt)
    if build["protocol_sha256"] != trial.shared.sha256(trial.REPORT / "protocol.json"):
        raise ValueError("The native construction is not pinned to the FIT-only protocol")
    if (build["original_fit_inputs"] != 8192 or sum(build["original_fit_positions"].values()) != 8188
            or any(build[k] for k in ("new_train_text_scans", "new_train_contexts_forwarded", "new_c4_prefix_tokens"))):
        raise ValueError("A candidate activity exceeded the frozen archived FIT scope")
    report = {}
    with ExitStack() as sources:
        parent = verified_checkpoint(trial.PARENT, sources)
        shard = parent.index["lm_head.weight"]
        parent_count = parent.parameter_count()
        parent_head_bytes = (trial.PARENT / shard).stat().st_size
        if not parent_count == trial.prior.PARENT_PARAMETERS:
            raise ValueError("The physical rank528 source count differs")
        for role in trial.ROLES:
            path = trial.OUT / role
            if trial.shared.sha256(path / trial.MANIFEST) != build["roles"][role]["manifest_sha256"]:
                raise ValueError("The independently loaded physical package changed")
            with ExitStack() as variants:
                candidate = verified_checkpoint(path, variants)
                c = candidate.parameter_count()
                if c != trial.TARGET:
                    raise ValueError("Incorrect physical rank budget")
                if not (path / trial.first.LAYOUT).samefile(trial.PARENT / trial.first.LAYOUT):
                    raise ValueError("The frozen output layout is not the original file")
                for key in ("lm_head.weight", "lm_head.anchor_gains"):
                    if not exact(candidate.tensor(key), parent.tensor(key)):
                        raise ValueError(f"The original exact tensor changed: {key}")
                basis = candidate.tensor("lm_head.basis")
                if not exact(basis, parent.tensor("lm_head.basis")[-trial.RANK:]):
                    raise ValueError("The physical basis is not the archived BF16 nested rank192 slice")
                for name, shape in (("basis", (trial.RANK, trial.prior.WIDTH)), ("coefficients", (trial.prior.TAIL, trial.RANK)),
                                    ("bias", (trial.prior.TAIL,))):
                    t = candidate.tensor("lm_head." + name)
                    if t.shape != shape or t.dtype != torch.bfloat16 or not t.isfinite().all():
                        raise ValueError(f"Invalid physical factor: {name}")
                with patch.object(trial.prior.previous, "PARENT", trial.PARENT):
                    unchanged, _ = remaining_tensors(path, parent, candidate, {})
                size = (path / shard).stat().st_size
                if parent_head_bytes - size != (parent_count - c) * 2:
                    raise ValueError("The head shard did not shrink by the actual BF16 weight bytes")
                report[role] = {"parameters": c, "same_exact_bf16_basis_rows": len(basis),
                                "unchanged_exact_output_rows": candidate.tensor("lm_head.weight").size(0),
                                "identical_hardlinked_files": unchanged + 1, "head_shard_bytes": size,
                                "head_shard_bytes_saved_vs_parent": parent_head_bytes - size}
                print(role, report[role], flush=True)
    trial.shared.save(trial.REPORT / "physical_axis_audit.json", {
        "construction_sha256": trial.shared.sha256(receipt),
        "original_fit_inputs": build["original_fit_inputs"], "roles": report,
    })


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
