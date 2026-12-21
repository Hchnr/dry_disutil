"""Verify both sides of the output-rank and exact-teacher-channel exchange."""

from collections import defaultdict
from contextlib import ExitStack

import torch
from safetensors.torch import load_file

from audit_olmo32b_rank1024_ffn_reinvestment import Checkpoint, audit_layer, exact
import olmo32b_rank_role_exchange as trial


def verified_checkpoint(path, scope):
    bundle = Checkpoint(path, scope)
    expected = defaultdict(set)
    for name, shard in bundle.index.items():
        expected[shard].add(name)
    if any(set(file.keys()) != expected[name] for name, file in bundle.shards.items()):
        raise ValueError("Unindexed or missing physical tensor")
    return bundle


def remaining_tensors(path, parent, candidate, build):
    manifest = trial.base.read(path/trial.MANIFEST)
    parent_manifest = trial.base.read(trial.PARENT/trial.MANIFEST)
    changed = set(build.get("changed_tensors", []))
    head = parent.index["lm_head.weight"]
    exempt = {head, trial.first.INDEX, "overlay.json", trial.first.LAYOUT}
    body_shards = {parent.index[key] for key in changed}
    if set(manifest["files"]) != set(parent_manifest["files"]) or parent.index != candidate.index:
        raise ValueError("An unchanged file or tensor mapping disappeared")
    hardlinked = set(manifest["files"]) - exempt - body_shards
    for name in hardlinked:
        if manifest["files"][name] != parent_manifest["files"][name] or not (path/name).samefile(trial.PARENT/name):
            raise ValueError(f"An unchanged file was not inherited: {name}")
    checked_tensors = 0
    for name in body_shards:
        if trial.shared.sha256(path/name) != manifest["files"][name]:
            raise ValueError("A changed body shard hash does not match the package")
        for key in parent.shards[name].keys():
            if key not in changed:
                if not exact(parent.tensor(key), candidate.tensor(key)):
                    raise ValueError(f"A tensor outside the intended restore changed: {key}")
                checked_tensors += 1
    for name in exempt:
        if trial.shared.sha256(path/name) != manifest["files"][name]:
            raise ValueError(f"A rewritten output file or metadata entry changed: {name}")
    return len(hardlinked), checked_tensors


def audit_head(path, role, parent, candidate):
    layout = trial.first.LAYOUT
    old = load_file(trial.PARENT/layout)["output_logical_rows"]
    new = load_file(path/layout)["output_logical_rows"]
    n = trial.base.read(path/trial.MANIFEST)["vocab_size"]
    if not old.equal(new) or len(new) != n + 4 * trial.TAIL or new[:n].sort().values.tolist() != list(range(n)):
        raise ValueError("The original logical output IDs or exact ancestors changed")
    for name in ("weight", "anchor_gains"):
        key = f"lm_head.{name}"
        if not exact(parent.tensor(key), candidate.tensor(key)):
            raise ValueError(f"Inheriting exact output values failed: {name}")
    rank = trial.RANKS[role]
    basis = candidate.tensor("lm_head.basis")
    if tuple(basis.shape) != (rank, trial.WIDTH) or not exact(parent.tensor("lm_head.basis")[-rank:], basis):
        raise ValueError("The installed basis is not the frozen nested BF16 slice")
    if tuple(candidate.tensor("lm_head.coefficients").shape) != (trial.TAIL, rank):
        raise ValueError("The physical coefficient matrix has a different rank")
    if role == trial.ROLES[1]:
        shard = candidate.index["lm_head.weight"]
        if not (path/shard).samefile(trial.OUT/trial.ROLES[0]/shard):
            raise ValueError("The restored arm must share the exact same rank-528 head")
    return {"rank": rank, "logical_ids": n, "exact_output_rows": n-trial.TAIL,
            "retained_bf16_axes": len(basis), "fixed_anchors_per_tail_row": 4}


def run():
    root = trial.REPORT
    construction = root/"construction.json"
    record = trial.base.read(construction)
    if record["protocol_sha256"] != trial.shared.sha256(root/"protocol.json"):
        raise ValueError("Wrong frozen source")
    result = {}
    with ExitStack() as original:
        parent = verified_checkpoint(trial.PARENT, original)
        teacher = verified_checkpoint(trial.body.SOURCE, original)
        for role in trial.ROLES:
            path = trial.OUT/role
            receipt = record["roles"][role]
            if trial.shared.sha256(path/trial.MANIFEST) != receipt["manifest_sha256"]:
                raise ValueError("Wrong physical candidate")
            with ExitStack() as scope:
                candidate = verified_checkpoint(path, scope)
                parameters = candidate.parameter_count()
                if parameters != trial.PARAMETERS[role]:
                    raise ValueError("Independent raw parameter count differs")
                head = audit_head(path, role, parent, candidate)
                unchanged_files, unchanged_tensors = remaining_tensors(path, parent, candidate, receipt)
                layers = [audit_layer(parent, candidate, teacher, p) for p in receipt.get("restoration", [])]
                restored = sum(len(p["restored_teacher_ids"]) for p in layers)
                if restored != (trial.PACKETS*trial.PACKET if role == trial.ROLES[1] else 0):
                    raise ValueError("The observed restore count changed")
                result[role] = {"parameters": parameters, "savings_vs_parent": parent.parameter_count()-parameters,
                                "head": head, "identical_hardlinked_files": unchanged_files,
                                "other_tensors_in_rewritten_body_shards_bit_exact": unchanged_tensors,
                                "teacher_restored": restored, "layers": layers}
                print(role, parameters, restored, flush=True)
    trial.shared.save(root/"physical_axis_audit.json", {"construction_sha256": trial.shared.sha256(construction),
                                                       "roles": result})


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
