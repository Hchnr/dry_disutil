"""Compare a qualified arithmetic writeback with intact donor weight differences."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import cosine_similarity

from scripts import fit_olmo31_unit_attention as fit
from scripts import probe_olmo31_unit_semantics as source
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "weight_geometry.json"


def tensor(path, key):
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        return checkpoint.get_tensor(key).float()


def power_direction(delta):
    row = delta.square().sum(dim=1).argmax()
    direction = delta[row] / delta[row].norm()
    for _ in range(12):
        direction = delta.T @ (delta @ direction)
        direction /= direction.norm()
    return direction


def donor_file(plan, role, key):
    entry = plan["models"][role]
    root = Path(entry["path"])
    index = source.read(root / "model.safetensors.index.json")
    path = root / index["weight_map"][key]
    verify(path, entry["shards"][path.name])
    return path


def norm(value):
    return float(torch.linalg.vector_norm(value, dtype=torch.float64))


def direction_cosine(first, second):
    if norm(first) == 0.0 or norm(second) == 0.0:
        return None
    return float(cosine_similarity(first, second, dim=0))


@torch.inference_mode()
def measure():
    model = source.read(fit.MODEL)
    protocol = source.freeze()
    check = source.read(fit.QUALIFICATION)
    if not check["cold_source_preserved"]:
        raise ValueError("Require the cold source-qualified physical checkpoint")
    verify(fit.MODEL, check["model_sha256"])
    verify(fit.CHECKPOINT / "model.safetensors", model["weights_sha256"])
    origin = Path(protocol["models"]["fixed_masked"]["path"]) / "model.safetensors"
    verify(origin, model["parent_weights_sha256"])
    key = model["changed_tensor"]
    base = tensor(origin, key)
    delta = tensor(fit.CHECKPOINT / "model.safetensors", key) - base
    q = power_direction(delta)
    action = delta @ q
    base_norm, writeback_norm, action_norm = map(norm, (base, delta, action))
    energy = (action_norm/writeback_norm)**2
    stats = {}
    projected = {}
    for role in source.ROLES[1:]:
        proposal = tensor(donor_file(protocol, role, key), key) - base
        direction = proposal @ q
        projected[role] = direction
        proposal_norm, direction_norm = norm(proposal), norm(direction)
        stats[role] = {"raw_relative_frobenius": proposal_norm/base_norm,
                       "identical_bf16_matrix": proposal_norm == 0.0,
                       "effective_right_direction_energy_fraction":
                           (direction_norm/proposal_norm)**2 if proposal_norm else None,
                       "projected_donor_vs_realized_writeback_cosine": direction_cosine(direction, action),
                       "projected_donor_vs_writeback_action_norm_ratio": direction_norm/action_norm,
                       "all_matrix_donor_vs_writeback_cosine": float((proposal*delta).sum(dtype=torch.float64))
                           /(proposal_norm*writeback_norm) if proposal_norm else None}
    record = {"checkpoint_receipt_sha256":sha(fit.MODEL),"cold_receipt_sha256":sha(fit.QUALIFICATION),
              "changed_tensor":key,"writeback_relative_frobenius":writeback_norm/base_norm,
              "dominant_writeback_right_direction_energy_fraction":energy,"donor_matrix_statistics":stats,
              "between_donor_projected_cosine":direction_cosine(*projected.values()),
              "scope":"The dominant right direction comes from the realized BF16 weight difference, "
                      "estimated by power iteration. Projected differences use that same input. "
                      "Cosines measure weight alignment. They do not assert behavioral transfer from that direction."}
    write_json(REPORT,record)
    print(record,flush=True)
    return record


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(4)
    measure()
