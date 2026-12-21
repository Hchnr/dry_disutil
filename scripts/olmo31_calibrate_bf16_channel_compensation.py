"""Select shared FFN compensation by native, rounded matrix outputs."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from scripts import olmo31_compensate_folded_channels as bridge

REPORT = bridge.REPORT.parent / "native_bf16_branch_compensation"
WORK = bridge.WORK.parent / "olmo31_native_bf16_branch_compensation"
LOCK = REPORT / "protocol.json"
SCALES, WIDTH, CHUNK = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0), 64, 256
io, trial = bridge.io, bridge.trial


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, expected in plan["pins"].items():
            io.verify(path, expected)
        return plan
    plan = bridge.freeze()
    inputs = (Path(__file__), Path(bridge.__file__), bridge.LOCK)
    result = plan | {"pins": {str(p): io.sha(p) for p in inputs}, "amplitudes": SCALES, "output_group_width": WIDTH,
                     "rule": "Reuse the frozen ridge estimate and exact source nullspace. For each 64-row group "
                             "choose the amplitude minimizing weighted squared error of the actual BF16 full down GEMM "
                             "on existing fit positions. Compare with complete anchor BF16 output. Use the first "
                             "minimum, and recompute all actual BF16 statistics on the resulting mixed rows. "
                             "Held teacher traces and validation results do not enter scale selection."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, result)
    return result


@torch.inference_mode()
def measured_scales(base, suspended, support, proposal, states, row_factor):
    if len(base) % WIDTH:
        raise ValueError("The fixed output group width must divide the real down projection")
    error = torch.zeros((len(SCALES), len(base) // WIDTH), dtype=torch.float64, device=base.device)
    original = base.index_select(1, support)
    candidate = suspended.clone()
    for x, importance in zip(states.split(CHUNK), row_factor.split(CHUNK), strict=True):
        target = F.linear(x, base).float()
        for i, scale in enumerate(SCALES):
            patch_weight = (original.float() + proposal * scale).bfloat16()
            candidate.index_copy_(1, support, patch_weight)
            distance = (F.linear(x, candidate).float() - target) * importance[:, None]
            error[i] += distance.unflatten(-1, (-1, WIDTH)).square().sum((0, 2), dtype=torch.float64)
    index = error.argmin(dim=0)
    lookup = torch.tensor(SCALES, device=base.device)
    return lookup[index].repeat_interleave(WIDTH), error, index


@torch.inference_mode()
def construct(model, tok, plan):
    guard, inputs, sources = bridge.fold.collect(model, tok, plan)
    teacher, cost = bridge.teacher_history(model, plan)
    groups = {k: v for k, v in teacher.items() if k.startswith("fit_")}
    offset = 0
    hidden = model.model.layers[-1].mlp.gate_proj.in_features
    for domain, queue in plan["guard"].items():
        rows = []
        for q in queue:
            size = len(q["input_ids"]) + len(guard[domain][q["id"]]["tokens"])
            rows.append(inputs[offset:offset + size, hidden:].contiguous())
            offset += size
        groups[f"guard_{domain}"] = rows
    if offset != len(inputs):
        raise ValueError("The native guard tape split lost positions")
    del inputs
    matrix, row_factor = bridge.weighted_states(groups)
    base = model.get_parameter(bridge.MATRIX).detach().clone()
    retired = torch.tensor(plan["channels"], device=base.device)
    spikes = torch.stack([sources[row["id"]]["activation"] for row in plan["positives"]])
    support, coefficients, fit = bridge.fit_map(matrix, row_factor, retired, spikes)
    original = base.index_select(1, support)
    proposal = base.index_select(1, retired).float() @ coefficients.T
    suspended = base.clone()
    suspended.index_fill_(1, retired, 0)
    amplitude, errors, choice = measured_scales(base, suspended, support, proposal, matrix, row_factor)
    del matrix, row_factor, suspended
    proposed = proposal * amplitude[:, None]
    repaired = (original.float() + proposed).bfloat16()
    actual = repaired.float() - original.float()
    measures = {k: bridge.local_metrics(v, base, retired, support, repaired, proposed)
                for k, v in (groups | teacher).items()}
    diagnostics = {"channels": retired.tolist(), "retained_support": support.tolist(), "fit": fit, "calibration_cost": cost,
                   "actual_bf16_source_output_l2": (spikes.float().index_select(1, support) @ actual.T).norm(dim=1).tolist(),
                   "physical_bf16_squared_motion": float(actual.square().sum(dtype=torch.float64)),
                   "bf16_values_changed_in_retained_columns": int((original != repaired).sum()),
                   "fit_and_unfitted_group_metrics": measures, "native_amplitude_choices": choice.tolist(),
                   "actual_bf16_fit_error_per_global_scale": errors.sum(dim=1).tolist(),
                   "actual_bf16_fit_error_per_group_scaled": float(errors.gather(0, choice[None]).sum())}
    print("physical amplitude count", torch.bincount(choice, minlength=len(SCALES)).tolist(), measures, flush=True)
    if torch.equal(repaired, original):
        io.write_json(REPORT / "no_op_fit.json", {"protocol_sha256": io.sha(LOCK), **diagnostics})
        raise SystemExit("Native calibration opted out in every output group; no new physical candidate")
    base.index_copy_(1, support, repaired)
    return guard, base, diagnostics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    locked = freeze()
    print("frozen native BF16 amplitude calibration", io.sha(LOCK), flush=True)
    with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        with patch.multiple(bridge, REPORT=REPORT, WORK=WORK, LOCK=LOCK, construct=construct):
            bridge.run(locked, device)
