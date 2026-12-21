"""Resume the frozen CPU audit with a refined BF16 control boundary match."""

from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo_ov_bf16_one_factor as frozen
from scripts.ifeval_run import sha, write_json
from scripts.olmo_swiglu_function_arithmetic import SEED, interpolate


def refine_boundary(w, delta, target, layer):
    try:
        return interpolate(w, delta, target, layer)
    except ValueError as failure:
        if str(failure) != "Reported physical Down doses did not match":
            raise

    def measure(scale):
        stored = (w + scale * delta).bfloat16()
        return stored, (stored.float() - w).square().sum(dtype=torch.float64).item()

    low, high = 0., 1.
    while measure(high)[1] < target:
        high *= 2
    for _ in range(26):
        middle = (low + high) / 2
        if measure(middle)[1] < target:
            low = middle
        else:
            high = middle
    lesser, base = measure(low)
    upper, _ = measure(high)
    changes = (lesser != upper).nonzero().flatten()
    rng = torch.Generator(device=w.device).manual_seed(SEED + layer)
    order = changes[torch.randperm(changes.numel(), device=w.device, generator=rng)]
    gains = (upper[order].double() - w[order].double()).square() - (lesser[order].double() - w[order].double()).square()
    prefix = torch.cat((gains.new_zeros(1), gains.cumsum(0)))
    length = int((prefix - (target - base)).abs().argmin())
    use = torch.arange(len(order), device=w.device) < length
    residual = target - base - float(prefix[length])
    corrections = 0
    for _ in range(8):
        if abs(residual) <= 1e-5 * target:
            break
        signed = torch.where(use, -gains, gains)
        miss = (signed - residual).abs()
        k = int(miss.argmin())
        if float(miss[k]) >= abs(residual):
            break
        residual -= float(signed[k])
        use[k] = ~use[k]
        corrections += 1
    take = order[use]
    lesser[take] = upper[take]
    actual = (lesser.float() - w).square().sum(dtype=torch.float64).item()
    if abs(actual / target - 1) > 1e-5:
        raise ValueError("The exact predeclared BF16 control-dose tolerance remains unmet")
    print("dose boundary refined", layer, corrections, abs(actual / target - 1), flush=True)
    return lesser, actual, (low + high) / 2, int(use.sum())


if __name__ == "__main__":
    frozen.check()
    lock = frozen.REPORT / "control_runtime_fix.json"
    evidence = {"plan_sha256": sha(frozen.PLAN), "source_sha256": sha(Path(frozen.__file__)),
                "pilot_selection_sha256": sha(frozen.REPORT / "selection.json"), "wrapper_sha256": sha(Path(__file__)),
                "scope": "The inherited boundary-prefix dose match exceeded its unchanged tolerance at head 26/9. Try the inherited solver unchanged first. Refine only a failed match with individual toggles between the same two adjacent BF16 endpoints. All candidate computations, heads, target and admission rule stay frozen."}
    if lock.exists() and frozen.read(lock) != evidence:
        raise ValueError("The control-dose runtime fix changed")
    if not lock.exists():
        write_json(lock, evidence)
    with patch.object(frozen, "interpolate", refine_boundary):
        frozen.run()
