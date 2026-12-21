"""Verify additional BF16 source doses without recalculating the role axes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import fit_olmo31_order_role_contrast as fit
from scripts.ifeval_run import sha, write_json

study, REPORT, WORK = fit.study, fit.REPORT, fit.WORK
LOCK = REPORT / "frontier_protocol.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    refs = (Path(__file__), Path(fit.__file__), fit.LOCK, *(REPORT / f"{r}_candidate.json" for r in fit.ARMS))
    plan = {"pins": {str(p): sha(p) for p in refs}, "doses": [.75, 1., 1.25, 1.5],
            "scope": "Larger fixed physical scales of the exact saved source axes. No refit or independent "
                     "outcomes. Choose the smallest dose with maximal source index decisions while preserving "
                     "every native scan and neutral choice."}
    write_json(LOCK, plan)
    return plan


def trial(model, captured, guards, source, old_greedy, index, scan, unit_delta, doses):
    expected = torch.tensor([q["choice_ids"][int(q["mode"] == "scan")] for q in source], device=model.weight.device)
    norm = model.weight.float().norm()
    entries, best = [], None
    for dose in doses:
        physical = (model.weight.float() + dose * unit_delta).to(torch.bfloat16)
        pred = model.infer(captured, physical).argmax(1)
        neutral = model.infer(guards, physical).argmax(1)
        stats = {"dose": dose, "relative_F": float((physical.float() - model.weight.float()).norm() / norm),
                 "index_winners": int((pred[index] == expected[index]).sum()),
                 "scan_preserved": int((pred[scan] == expected[scan]).sum()),
                 "neutral_preserved": int((neutral == old_greedy).sum())}
        entries.append(stats)
        if stats["scan_preserved"] == len(scan) and stats["neutral_preserved"] == len(old_greedy):
            score = (stats["index_winners"], -dose)
            if best is None or score > best[0]:
                best = score, physical.cpu(), stats
    return entries, best


@torch.inference_mode()
def run(arm, gpu):
    plan = freeze()
    role = f"{arm}_frontier"
    dest = REPORT / f"{role}_candidate.json"
    if dest.exists():
        return study.leases.pinned(dest)
    base = study.leases.pinned(REPORT / "fixed_masked_source.json")
    first = study.leases.pinned(REPORT / f"{arm}_candidate.json")
    axes = WORK / f"{arm}_axes.npz"
    if sha(axes) != first["pins"].get(str(axes)):
        raise ValueError("The dose study requires the exact saved source axes")
    ref = study.freeze()["models"]["fixed_masked"]
    index, scan = fit.source_groups(base["rows"])
    refs = [LOCK, axes, REPORT / "fixed_masked_source.json"]
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        captured = fit.open_arrays(base, device)
        guards, old_greedy = fit.guard_bank(fit.freeze(), device)
        with np.load(axes, allow_pickle=False) as bank:
            delta = torch.from_numpy(bank["output_axis"][:, None] * bank["read_axis"][None]).to(
                dtype=torch.float32, device=device
            )
        model = fit.Geometry(ref, device)
        entries, best = trial(model, captured, guards, base["rows"], old_greedy, index, scan, delta, plan["doses"])
        record = {"role": role, "gpu": gpu, "tested": entries, "cold_eligible": bool(best and best[0][0] > 1)}
        if record["cold_eligible"]:
            record["selected"] = best[2]
            record["model"] = fit.gate.prior.export(ref, model.name, best[1], (WORK / role).resolve())
    record["pins"] = {str(p): sha(p) for p in refs}
    write_json(dest, record)
    print({k: v for k, v in record.items() if k not in ("pins", "model")}, flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("freeze", *fit.ARMS))
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    if args.arm == "freeze":
        freeze()
    else:
        run(args.arm, args.gpu)
