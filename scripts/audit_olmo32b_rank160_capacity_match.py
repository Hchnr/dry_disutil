"""Audit the uniform and profiled rank160 packages as exact byte controls."""

from contextlib import ExitStack
from unittest.mock import patch

from safetensors.torch import load_file
import torch

from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint
import olmo32b_rank160_capacity_match as trial


def run():
    root = trial.REPORT
    construction = root / "construction.json"
    record = trial.base.read(construction)
    order_path = root / "physical_group_order.json"
    if (record["protocol_sha256"] != trial.shared.sha256(root / "protocol.json")
            or record["group_order_sha256"] != trial.shared.sha256(order_path)):
        raise ValueError("The recorded profile routing or FIT-only protocol changed")
    if (sum(record["original_fit_positions"].values()) != 8188
            or any(record[key] for key in ("new_text_scans", "new_fit_tokens", "new_c4_prefix_tokens"))):
        raise ValueError("Matched rank160 exceeded the frozen archived FIT input scope")
    old_path = trial.midpoint.PARENT
    layout_old = load_file(old_path / trial.first.LAYOUT)["output_logical_rows"].long()
    group = trial.base.read(order_path)
    order = torch.tensor(group["original_tail_positions_by_physical_group"])
    normal = torch.arange(trial.prior.TAIL)
    if not order.sort().values.equal(normal):
        raise ValueError("The learned physical group map is not a permutation")
    audit = {}
    with ExitStack() as old:
        parent = verified_checkpoint(old_path, old)
        raw_basis = parent.tensor("lm_head.basis")
        exact_n = parent.tensor("lm_head.weight").size(0)
        vocab = exact_n + trial.prior.TAIL
        logical_old = layout_old[:vocab]
        tail_old = logical_old.argsort()[-trial.prior.TAIL:]
        ancestral = layout_old[vocab:].reshape(trial.prior.TAIL, 4)
        for role in trial.ROLES:
            path = trial.OUT / role
            profiled = role == trial.ROLES[1]
            shape = (trial.COMMON + trial.SHADOW, trial.COMMON + trial.LOCAL) if profiled else (trial.RANK, trial.RANK)
            expected_basis = (torch.cat((raw_basis[-trial.COMMON:], raw_basis[-shape[0]:-trial.COMMON]), 0)
                              if profiled else raw_basis[-trial.RANK:])
            wanted = order if profiled else normal
            if trial.shared.sha256(path / trial.prior.MANIFEST) != record["roles"][role]["manifest_sha256"]:
                raise ValueError("Wrong native rank160 candidate")
            actual_layout = load_file(path / trial.first.LAYOUT)["output_logical_rows"].long()
            exact_ids = logical_old < exact_n
            if (not actual_layout[:vocab][exact_ids].equal(logical_old[exact_ids])
                    or not actual_layout[:vocab][tail_old[wanted]].equal(exact_n+normal)
                    or not actual_layout[vocab:].reshape(-1, 4).equal(ancestral[wanted])):
                raise ValueError("A logical exact output, tail order, or inherited reference changed")
            with ExitStack() as artifacts:
                candidate = verified_checkpoint(path, artifacts)
                parameters = candidate.parameter_count()
                if (parameters != trial.TARGET or not exact(candidate.tensor("lm_head.basis"), expected_basis)
                        or not exact(candidate.tensor("lm_head.anchor_gains"), parent.tensor("lm_head.anchor_gains")[wanted])
                        or not exact(candidate.tensor("lm_head.weight"), parent.tensor("lm_head.weight"))):
                    raise ValueError("A rank160 native shape, exact output, or basis changed")
                for name, dimensions in (("basis", (shape[0], trial.prior.WIDTH)),
                                         ("coefficients", (trial.prior.TAIL, shape[1])), ("bias", (trial.prior.TAIL,))):
                    t = candidate.tensor("lm_head." + name)
                    if t.dtype != torch.bfloat16 or t.shape != dimensions or not t.isfinite().all():
                        raise ValueError(f"Wrong or non-finite BF16 {name}")
                shard = candidate.index["lm_head.weight"]
                with patch.object(trial.prior.previous, "PARENT", old_path):
                    hardlinked, _ = remaining_tensors(path, parent, candidate, {})
                audit[role] = {"parameters": parameters, "head_shard_bytes": (path / shard).stat().st_size,
                               "layout_bytes": (path / trial.first.LAYOUT).stat().st_size, "head_shapes": list(shape),
                               "hardlinked_same_body_and_tokenizer_files": hardlinked,
                               "same_exact_rows": exact_n, "same_logical_tail_ids": len(tail_old)}
            print(role, audit[role], flush=True)
        u, s = (audit[role] for role in trial.ROLES)
        if (u["parameters"], u["head_shard_bytes"], u["layout_bytes"]) != (s["parameters"], s["head_shard_bytes"], s["layout_bytes"]):
            raise ValueError("The profiled and uniform packed native budgets do not match")
    trial.shared.save(root / "physical_axis_audit.json", {"construction_sha256": trial.shared.sha256(construction),
                                                         "roles": audit})


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
