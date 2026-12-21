"""Measure the physical support and equal dose of the single edited tensor."""

import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from scripts import olmo3_causal_late_margin_fit as fit
from scripts import olmo3_causal_late_margin_probe as probe
from scripts.ifeval_run import sha, verify, write_json


def tensor_slice(stack, spec):
    root = Path(spec["path"])
    mapping = probe.fit_read(root / "model.safetensors.index.json")["weight_map"]
    part = mapping[fit.TARGET]
    verify(root / part, spec["shards"][part])
    shard = stack.enter_context(safe_open(root / part, framework="pt", device="cpu"))
    return shard.get_slice(fit.TARGET)


def audit():
    protocol = probe.freeze()
    proof = probe.REPORT / "construction.json"
    summary = probe.fit_read(proof)
    path = {"mixed": protocol["model"]} | summary["checkpoint_out"]
    energy = {r: [] for r in fit.ARMS}
    entries = dict.fromkeys(fit.ARMS, 0)
    overlap, cross, baseline = 0, 0.0, 0.0
    with ExitStack() as stack:
        handles = {r: tensor_slice(stack, s) for r, s in path.items()}
        size = handles["mixed"].get_shape()
        for start in range(0, size[0], 192):
            sl = slice(start, start + 192)
            origin = handles["mixed"][sl].float()
            baseline += origin.square().sum(dtype=torch.float64).item()
            da, db = (handles[r][sl].float() - origin for r in fit.ARMS)
            cross += (da * db).sum(dtype=torch.float64).item()
            overlap += int((da.ne(0) & db.ne(0)).sum())
            for r, delta in zip(fit.ARMS, (da, db), strict=True):
                entries[r] += int(delta.ne(0).sum())
                energy[r].extend(delta.square().sum(dim=1, dtype=torch.float64).tolist())
    totals = {}
    for role, rows in energy.items():
        ordered = np.sort(rows)[::-1]
        total = float(sum(rows))
        totals[role] = {"l2": math.sqrt(total), "squared_dose": total,
                        "edited_coordinates": entries[role], "total_coordinates": math.prod(size),
                        "relative_weight_frobenius": math.sqrt(total / baseline),
                        "top_one_percent_rows_dose_share": sum(ordered[:math.ceil(.01 * len(ordered))]) / total,
                        "top_ten_percent_rows_dose_share": sum(ordered[:math.ceil(.1 * len(ordered))]) / total}
    result = {"pins": {str(f): sha(f) for f in (Path(__file__), proof, probe.LOCK)}, "tensor": fit.TARGET,
              "arms": totals, "displacement_cosine": cross / math.prod(d["l2"] for d in totals.values()),
              "support_overlap": overlap, "support_jaccard": overlap / (sum(entries.values()) - overlap)}
    write_json(probe.REPORT / "physical_writeback_geometry.json", result)
    print(result)


if __name__ == "__main__":
    audit()
