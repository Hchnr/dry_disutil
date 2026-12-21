"""Match a scalar donor control through discrete BF16 dose jumps."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import build_olmo31_history_preserving_code_merge as experiment
from scripts.ifeval_run import sha, verify, write_json

PLAN = experiment.REPORT / "control_quantization_protocol.json"
OUT = experiment.REPORT / "control_quantization.json"
SEED = 20261219


def freeze():
    experiment.freeze()
    if PLAN.exists():
        p = experiment.read(PLAN)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return
    sources = (Path(__file__), Path(experiment.__file__), experiment.LOCK)
    p = {
        "sources": {str(path): sha(path) for path in sources},
        "seed": SEED,
        "recovery_trigger": "The original 17-step bisection failed its fixed per-layer BF16 dose tolerance "
                            "during construction, before exporting either checkpoint or seeing scores. "
                            "BF16 dose can jump in aggregate when many coordinates round at the same scalar.",
        "solution": "Find the adjacent decoded BF16 matrices around the requested dose. Mix only the "
                    "coordinates that differ between those monotone endpoints, in fixed seeded order, "
                    "to achieve the same dose. The native tensors, shape, and per-layer dose tolerance "
                    "are unchanged. No activations, case identities, or task scores choose the rounding.",
    }
    write_json(PLAN, p)


def match(base, direction, target, notes):
    if target <= 0:
        raise ValueError("Expected a nonzero physical BF16 update")
    device, reference = base.device, base.flatten()

    def at(scalar):
        candidate = (base + direction * scalar).bfloat16()
        dose = float((candidate.float() - base).square().sum(dtype=torch.float64))
        return candidate, dose

    left, right = 0., 2.
    low, low_dose = at(left)
    high, high_dose = at(right)
    if not low_dose <= target <= high_dose:
        raise ValueError("The declared scalar bracket cannot represent the desired physical dose")
    for _ in range(26):
        middle = (left + right) / 2
        sample, sample_dose = at(middle)
        if sample_dose < target:
            left, low, low_dose = middle, sample, sample_dose
        else:
            right, high, high_dose = middle, sample, sample_dose
    candidates = (low.reshape(-1) != high.reshape(-1)).nonzero().flatten()
    amount = 0
    if candidates.numel():
        generator = torch.Generator(device=device).manual_seed(SEED + len(notes))
        indices = candidates[torch.randperm(len(candidates), generator=generator, device=device)]
        hi_values = high.flatten()[indices]
        old = reference[indices].double()
        delta = (hi_values.double() - old).square() - (low.flatten()[indices].double() - old).square()
        if torch.any(delta < 0):
            raise ValueError("Nonmonotone BF16 dose along the frozen control direction")
        added = torch.cat((delta.new_zeros(1), delta.cumsum(0)))
        pos = int(torch.searchsorted(added, target - low_dose).clamp(1, len(added) - 1))
        amount = min((pos - 1, pos), key=lambda i: abs(low_dose + float(added[i]) - target))
        low.flatten().index_copy_(0, indices[:amount], hi_values[:amount])
    matched = float((low.float() - base).square().sum(dtype=torch.float64))
    if abs(matched / target - 1) > .002:
        raise ValueError("The BF16 rounding control failed the original dose tolerance")
    notes.append({"target": target, "actual": matched, "left": left, "right": right,
                  "left_dose": low_dose, "right_dose": high_dose,
                  "differing_coordinates": len(candidates), "upper_coordinates_used": amount})
    print("quantized dose matched", len(notes), abs(matched / target - 1), len(candidates), amount, flush=True)
    return low, matched, (left + right) / 2


def build(device):
    freeze()
    if experiment.EXPORT.exists():
        verify(experiment.LOCK, experiment.read(experiment.EXPORT)["protocol_sha256"])
        verify(PLAN, experiment.read(OUT)["recovery_protocol_sha256"])
        return
    notes = []
    with patch.object(experiment.fitter, "at_matched_dose", lambda a, delta, dose: match(a, delta, dose, notes)):
        experiment.build(device)
    write_json(OUT, {"recovery_protocol_sha256": sha(PLAN), "checkpoint_manifest_sha256": sha(experiment.EXPORT),
                     "layers": notes})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("device")
    args = cli.parse_args()
    build(args.device)
