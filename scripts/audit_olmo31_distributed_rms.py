"""Assess RMS reconstruction with existing PCA outputs and no additional checkpoint bytes."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill.compact_rms_energy import DistributedRmsProjection
from scripts import olmo31_large_compact_rms_calibration as parent
from scripts.ifeval_run import sha, verify, write_json

REPORT = parent.REPORT.with_name("distributed_rms")
WORK = parent.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"


def freeze():
    plan = parent.freeze()
    files = (Path(__file__), parent.LOCK, Path("src/drydistill/compact_rms_energy.py"))
    metadata = {
        "pins": {str(f): sha(f) for f in files},
        "old_body_sha256": plan["large"]["model_sha256"], "dense_head_shards": plan["dense"]["shards"],
        "scope": "The fixed 1.61241168% pure-PCA layout and fitted two-row head. Keep every parameter's exact "
                 "bytes. Scatter all 16 PCA outputs into distinct zero-gain coordinates instead of rounding "
                 "the norm into a single BF16 lane. No additional GEMM or calibration. Pair exact native "
                 "B8 histories to the stock runtime and dense model. No authored benchmark results are read.",
        "gate": plan["gate"],
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCK.exists() and parent.READ(LOCK) != metadata:
        raise ValueError("The distributed PCA contract changed")
    if not LOCK.exists():
        write_json(LOCK, metadata)
    return plan


@torch.inference_mode()
def run(plan, group, device):
    diagnostic = REPORT/f"{group}.json"
    if diagnostic.exists():
        proof = parent.READ(diagnostic)
        verify(LOCK, proof["protocol_sha256"])
        verify(proof["raw"], proof["raw_sha256"])
        return
    source = parent.REPORT/f"{group}.json"
    receipt = parent.READ(source)
    verify(parent.LOCK, receipt["protocol_sha256"])
    verify(receipt["raw"], receipt["raw_sha256"])
    raw = parent.READ(receipt["raw"])
    dense, compact = parent.open_models(plan, device)
    bank = parent.projection_inventory(dense, compact)
    dense_ids = torch.tensor(np.asarray(raw["log"]["dense"])[...,0], device=device, dtype=torch.long)
    with ExitStack() as overrides:
        for (i,s), (_, thin, norm, _) in bank.items():
            attn = compact.model.layers[i].self_attn
            overrides.enter_context(patch.object(attn, f"{s}_proj", DistributedRmsProjection(thin, norm.weight)))
        log, mask = parent.replay.replay(compact, group, plan, dense_ids)
    if not np.array_equal(mask, raw["mask"]):
        raise ValueError("Different fixed native history or shape")
    target = WORK/f"{group}.json"
    parent.replay.old.SAVE(target, {"log": log.tolist(), "cases": raw["ids"], "mask": mask.tolist()})
    proof = {"protocol_sha256": sha(LOCK), "raw": str(target), "raw_sha256": sha(target),
             "parent_raw_receipt": str(source), "parent_raw_receipt_sha256": sha(source),
             "projection_count": len(bank)}
    write_json(diagnostic, proof)
    print(group, "distributed decisions", int(mask.sum()), "mismatches",
          int((mask & (log[...,0] != np.asarray(raw["log"]["dense"])[...,0])).sum()), flush=True)


def paired(plan):
    result, recorded = {}, {}
    for group in parent.GROUPS:
        receipt = REPORT/f"{group}.json"
        new = parent.READ(receipt)
        verify(LOCK, new["protocol_sha256"])
        verify(new["raw"], new["raw_sha256"])
        verify(new["parent_raw_receipt"], new["parent_raw_receipt_sha256"])
        p = parent.READ(new["parent_raw_receipt"])
        verify(p["raw"], p["raw_sha256"])
        measured, usual = parent.READ(new["raw"]), parent.READ(p["raw"])
        mask = np.asarray(measured["mask"], dtype=bool)
        old, dense = (np.asarray(usual["log"][k]) for k in ("pca", "dense"))
        distributed = np.asarray(measured["log"])
        at = np.arange(len(mask))[:,None]
        for split, labels in (("all", measured["cases"]), ("verification", plan["validation_math"])):
            valid = mask & np.isin(measured["cases"], labels)[None,:]
            wrong, was_wrong = distributed[...,0]!=dense[...,0], old[...,0]!=dense[...,0]
            improved = valid & was_wrong & ~wrong
            lost = valid & wrong & ~was_wrong
            details = {
                "decision_positions": int(valid.sum()), "stock_disagreement": int((valid & was_wrong).sum()),
                "distributed_disagreement": int((valid & wrong).sum()),
                "restored_to_dense": int(improved.sum()), "introduced_vs_dense": int(lost.sum()),
                "late_net_restored": int((improved & (at>=256)).sum()-(lost & (at>=256)).sum()),
                "early_introduced": int((lost & (at<32)).sum()),
                "stock_target_logit_abs_error": float(np.abs((old[...,3]-dense[...,3])[valid]).mean()),
                "distributed_target_logit_abs_error": float(np.abs((distributed[...,3]-dense[...,3])[valid]).mean()),
            }
            result.setdefault(group,{})[split] = details
        recorded[str(receipt)] = sha(receipt)
    held = [pane["verification"] for pane in result.values()]
    qualifies = (all(x["distributed_disagreement"] <= x["stock_disagreement"] for x in held)
                 and not any(x["early_introduced"] for x in held)
                 and sum(x["late_net_restored"] for x in held)>0)
    proof = {"protocol_sha256": sha(LOCK), "paired_receipts": recorded, "results": result,
             "meets_old_native_gate": qualifies}
    write_json(REPORT/"comparison.json", proof)
    print(result, "gate", qualifies, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", *parent.GROUPS, "report"))
    cli.add_argument("--device", type=int, choices=(2, 3), default=2)
    arg = cli.parse_args()
    plan = freeze()
    if arg.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif arg.stage == "report":
        paired(plan)
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", arg.device)
        torch.cuda.set_device(device)
        lease = parent.role.held.native.official.linear.WORK.parent/f"cuda{arg.device}.lease"
        with lease.open("a") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX)
            run(plan, arg.stage, device)
