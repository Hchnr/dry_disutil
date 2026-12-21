"""Realize the depth control across the discontinuity in its BF16 dose."""

import fcntl
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_attention_terminal_transport as design
from scripts.ifeval_run import sha, verify, write_json

LOCK = design.REPORT / "control_realization_protocol.json"


def freeze():
    files = (design.LOCK, design.REPORT / "directed.json", design.REPORT / "fit.json", Path(__file__))
    if LOCK.exists():
        receipt = design.READ(LOCK)
        for name, digest in receipt["pins"].items():
            verify(Path(name), digest)
        return receipt
    receipt = {
        "pins": {str(p): sha(p) for p in files},
        "rule": "Repeat the original twelve scalar bisections. If the two actual BF16 levels straddle the target, "
        "take the upper rounded value in a cumulative row-major prefix of the changed matrices, in frozen group "
        "and layer order; retain the lower rounded value elsewhere. Use the closer of the two prefix lengths "
        "where the cumulative squared displacement crosses the target. Score no external task before realization.",
        "tolerance_fraction": .01,
    }
    write_json(LOCK, receipt)
    return receipt


@torch.inference_mode()
def construct(plan, lock, protocol):
    directed = design.READ(design.REPORT / "directed.json")
    fit = design.READ(design.REPORT / "fit.json")
    target = fit["actual_bf16_energy"]
    coefficients = np.roll(np.array(directed["coefficients"]).reshape(2, 4), 2, axis=1).ravel()
    model = design.load_model(Path(lock["models"][design.FIXED]["path"]), design.GPU)
    delta = design.Delta(model, lock)
    low, high = 0., 4.
    for _ in range(12):
        mid = (low + high) / 2
        if sum(s["energy"] for s in delta.apply(mid * coefficients, measure=True)) < target:
            low = mid
        else:
            high = mid
    levels = [sum(s["energy"] for s in delta.apply(x * coefficients, measure=True)) for x in (low, high)]
    if not levels[0] <= target <= levels[1]:
        raise ValueError("Rounded scalar endpoints do not bracket the locked energy")
    remaining = target - levels[0]
    boundary = None
    stats = []
    for group, (amount, items) in enumerate(zip(coefficients, delta.layers, strict=True)):
        energy, coordinates = 0., 0
        for layer, (weight, anchor, d) in enumerate(items):
            lowered = (anchor.float() + float(low * amount) * d).to(torch.bfloat16)
            raised = (anchor.float() + float(high * amount) * d).to(torch.bfloat16)
            e_low = (lowered.float() - anchor.float()).square()
            e_high = (raised.float() - anchor.float()).square()
            increment = (e_high - e_low).flatten()
            if bool((increment < 0).any()):
                raise ValueError("BF16 bracket was nonmonotone along the rotated direction")
            whole = float(increment.sum(dtype=torch.float64))
            if boundary is not None:
                weight.copy_(lowered)
            elif whole <= remaining:
                weight.copy_(raised)
                remaining -= whole
            else:
                cumulative = increment.cumsum(0, dtype=torch.float64)
                i = int(torch.searchsorted(cumulative, remaining))
                a = float(cumulative[i - 1]) if i else 0.
                b = float(cumulative[i])
                take = i + 1 if remaining - a > b - remaining else i
                weight.copy_(lowered)
                weight.flatten()[:take].copy_(raised.flatten()[:take])
                boundary = {"group": list(design.GROUPS[group]), "within_group_layer": layer, "prefix": take}
            energy += float((weight.float() - anchor.float()).square().sum(dtype=torch.float64))
            coordinates += int((weight.view(torch.int16) != anchor.view(torch.int16)).count_nonzero())
        stats.append({"energy": energy, "coordinates": coordinates})
    realized = sum(s["energy"] for s in stats)
    if abs(realized / target - 1) > protocol["tolerance_fraction"]:
        raise ValueError("The exact same-dose control is physically infeasible")
    with olmo_layer_rope(model):
        margins = design.margins(design.score_actions(model, lock["training"]), fit["actions"])
    design.publish(model, plan, lock, design.ROLES[1], coefficients.tolist(), stats,
                   np.asarray(directed["margins_before"]), margins)
    write_json(design.REPORT / "control_realization.json", {
        "realization_protocol_sha256": sha(LOCK), "control_manifest_sha256": sha(design.REPORT / "depth_rotated.json"),
        "target": target, "energy": realized, "relative_difference": realized / target - 1,
        "scales": [low, high], "scalar_energies": levels, "mixed_tensor": boundary,
    })


if __name__ == "__main__":
    protocol = freeze()
    plan, lock = design.freeze()
    print("dose realization protocol", sha(LOCK), flush=True)
    with design.LEASE.open("r+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(design.GPU)
        construct(plan, lock, protocol)
