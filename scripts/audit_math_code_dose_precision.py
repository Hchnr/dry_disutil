"""Measure BF16 export discontinuities close to fixed task-arithmetic coefficients."""

import argparse
from pathlib import Path

import torch

from drydistill.fusion_export import Weights
from scripts import math_code_axis_merge as parent
from scripts import math_code_revision as pilot
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

DOSES = (0.25, 0.5, 0.51, 0.75, 1.0)
EPSILON = 2**-12
CHUNK = 2**20
METRICS = (
    "coordinates", "donor_nonzero", "exponent_changes", "jump_coordinates",
    "exact_tie_jump_coordinates", "opposite_jump_coordinates", "donor_energy", "jump_energy", "fp32_chord_energy",
)
AUDIT = REPORTS / "math_code_dose_precision.json"


def measure(anchor, donor, base):
    total = torch.zeros((len(DOSES), len(METRICS)), device=anchor.device, dtype=torch.float64)
    anchor, donor, base = (value.reshape(-1) for value in (anchor, donor, base))
    for start in range(0, anchor.numel(), CHUNK):
        section = slice(start, start + CHUNK)
        point = anchor[section].float()
        direction = donor[section].float() - base[section].float()
        nonzero = direction.ne(0)
        exponent_changes = (
            (anchor[section].view(torch.int16) & 0x7f80) != (base[section].view(torch.int16) & 0x7f80)
        ).sum()
        energy = direction.square().sum(dtype=torch.float64)
        for index, dose in enumerate(DOSES):
            before = point + (dose - EPSILON) * direction
            after = point + (dose + EPSILON) * direction
            previous = before.to(torch.bfloat16)
            following = after.to(torch.bfloat16)
            left = previous.float()
            right = following.float()
            step = right - left
            changed = step.ne(0)
            nominal = point + dose * direction
            adjacent = torch.nextafter(previous, following) == following
            tie_cross = changed & adjacent & (nominal - left == right - nominal)
            total[index] += torch.stack((
                energy.new_tensor(direction.numel()),
                nonzero.sum(),
                exponent_changes,
                changed.sum(),
                tie_cross.sum(),
                (step * direction < 0).sum(),
                energy,
                step.square().sum(dtype=torch.float64),
                (after - before).square().sum(dtype=torch.float64),
            ))
    return total.cpu()


def summarize(totals):
    result = {}
    for dose, row in zip(DOSES, totals.tolist(), strict=True):
        stats = dict(zip(METRICS, row, strict=True))
        if stats["jump_coordinates"] > stats["donor_nonzero"] or stats["opposite_jump_coordinates"]:
            raise ValueError("The rounding jump violated monotonicity")
        stats["relative_jump_coordinates"] = stats["jump_coordinates"] / stats["coordinates"]
        stats["relative_exact_tie_jumps"] = stats["exact_tie_jump_coordinates"] / max(1, stats["jump_coordinates"])
        stats["relative_jump_norm_vs_donor"] = (stats["jump_energy"] / stats["donor_energy"]) ** 0.5
        stats["jump_norm_amplification"] = (stats["jump_energy"] / stats["fp32_chord_energy"]) ** 0.5
        result[str(dose)] = stats
    return result


@torch.inference_mode()
def run(device):
    cfg = read_json(parent.PLAN)
    parent.freeze(cfg)
    sources = {}
    for role, (name, checksum) in cfg["sources"].items():
        directory = pilot.MODELS / name
        verify(directory / "source.json", checksum)
        sources[role] = Weights(directory)
    by_projection = {p: torch.zeros((len(DOSES), len(METRICS)), dtype=torch.float64) for p in cfg["projections"]}
    for layer in range(32):
        for projection in by_projection:
            branch = "self_attn" if projection in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
            key = f"model.layers.{layer}.{branch}.{projection}.weight"
            by_projection[projection] += measure(*(
                sources[role].tensor(key, device) for role in ("anchor", "donor", "base")
            ))
        if (layer + 1) % 8 == 0:
            print("Measured layers", layer + 1, flush=True)
    total = summarize(sum(by_projection.values()))
    write_json(AUDIT, {
        "parent_lock_sha256": sha(parent.LOCK),
        "script_sha256": sha(Path(__file__)),
        "uses_text_or_model_forward": False,
        "epsilon": EPSILON,
        "doses": DOSES,
        "metrics": total,
        "by_projection": {name: summarize(values) for name, values in by_projection.items()},
    })
    for dose, row in total.items():
        print(dose, row["jump_coordinates"], row["relative_jump_coordinates"], row["jump_norm_amplification"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    run(parser.parse_args().device)
