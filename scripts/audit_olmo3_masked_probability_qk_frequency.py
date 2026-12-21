"""Measure physical Q/K motion outside each row's native RoPE plane span."""

from contextlib import ExitStack
from pathlib import Path

import torch

from scripts.ifeval_run import sha, write_json
from scripts.olmo3_coupled_ov_fusion import Checkpoint
from scripts.olmo3_masked_probability_qk import BRANCHES, LOCK, REPORT, freeze, read


def audit(device):
    protocol = freeze()
    active = REPORT / "native.json"
    specs = {role: protocol["models"][role] for role in ("mixed", "geometric")}
    specs["native"] = read(active)["model"]
    outcomes = []
    with ExitStack() as stack:
        checkpoints = {r: Checkpoint(stack, p) for r, p in specs.items()}
        for layer in protocol["layers"]:
            branches = {}
            for key in BRANCHES:
                name = f"model.layers.{layer}.self_attn.{key}_proj.weight"
                original = checkpoints["mixed"].tensor(name).reshape(32, 2, 64, 4096)
                w = original.transpose(1, 2).to(device, torch.float64)
                plane_gram_inverse = torch.linalg.pinv(w @ w.mT, hermitian=True, rtol=1e-12)
                fitted = {}
                for role in ("geometric", "native"):
                    updated = checkpoints[role].tensor(name).reshape_as(original).transpose(1, 2).to(device, torch.float64)
                    difference = updated - w
                    cross = difference @ w.mT
                    total = difference.square().sum(dim=(-2, -1))
                    in_plane = ((cross @ plane_gram_inverse) * cross).sum(dim=(-2, -1))
                    off = (total - in_plane).clamp_min(0)
                    fitted[role] = {"total_squared_writeback": total.sum(dim=-1).tolist(),
                                    "outside_plane_squared_writeback": off.sum(dim=-1).tolist()}
                branches[key] = fitted
            outcomes.append({"layer": layer, "branches": branches})
            print(layer, flush=True)
    totals = {}
    for role in ("geometric", "native"):
        records = [layer["branches"][b][role] for layer in outcomes for b in BRANCHES]
        energy = sum(sum(r["total_squared_writeback"]) for r in records)
        across = sum(sum(r["outside_plane_squared_writeback"]) for r in records)
        totals[role] = {"total": energy, "outside_plane": across, "outside_plane_fraction": across / energy}
    receipt = {"pins": {str(p): sha(p) for p in (Path(__file__), LOCK, active)}, "totals": totals,
               "method": "For each physical BF16 Q/K row pair, project its displacement onto the span of the two "
                         "parent rows with the same RoPE frequency. Gram pseudoinverse at relative cutoff 1e-12. "
                         "Report the fraction of total physical squared displacement outside those spans. This "
                         "quantity also includes BF16 rounding outside the original spans.",
               "layers": outcomes}
    write_json(REPORT / "physical_frequency_audit.json", receipt)


if __name__ == "__main__":
    with torch.inference_mode():
        audit("cpu")
