"""Replay prior compensation from its archived pairs without repeating candidate search."""

from pathlib import Path
from unittest.mock import patch

import torch

import score_qwen15b_ffn224_constrained_merges as trial
from drydistill.eval_data import sha256
from drydistill.eval_run import save


def replay(model, originals, training, old):
    depth, device = trial.DEPTH, trial.DEVICE
    with patch.object(depth,"DEVICE",device):
        fit, receipt = depth.fit_traces(model,training)
    widths, straight, full = {},{},{}
    with torch.inference_mode():
        for i in trial.LAYERS:
            layer = old["layers"][str(i+1)]
            gone = torch.tensor(layer["removed"],device=device)
            kept = torch.tensor(layer["support"],device=device)
            down = originals[i]["down_proj"]
            mask = torch.ones(down.shape[1],device=device,dtype=torch.bool)
            mask[gone] = False
            widths[i] = mask.nonzero().flatten()
            straight[i] = down[:,widths[i]].contiguous()
            if not layer["protected_fold_accepted"]:
                full[i] = straight[i]
                continue
            # Pad unused pairs to retain the original 128-column GEMM topology.
            n = trial.endpoint.SHORT*trial.endpoint.OPTIONS
            ix = torch.arange(n,device=device)%len(gone)
            delete, support = gone[ix], kept[ix]
            deleted_w, retained_w = down[:,delete].float(), down[:,support].float()
            numerator,denominator = [],[]
            for clips in depth.prior.by_domain(fit,i).values():
                fx = torch.cat([t["features"][:,support].float()*t["normalizer"][:,None] for t in clips])
                fy = torch.cat([t["features"][:,delete].float()*t["normalizer"][:,None] for t in clips])
                g = torch.cat([t["gradient"].float()@deleted_w for t in clips]).square()
                sensitivity = .5 + .5*(g/g.mean(0).clamp_min(1e-20)).clamp_max(4)
                numerator.append((sensitivity*fx*fy).mean(0))
                denominator.append((sensitivity*fx.square()).mean(0))
            coeff = torch.stack(numerator).sum(0)/torch.stack(denominator).sum(0).clamp_min(1e-20)
            delta = deleted_w*coeff
            clip = (trial.endpoint.LIMIT*retained_w.norm(dim=0)/delta.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
            changed = straight[i].clone()
            loc = torch.searchsorted(widths[i],kept)
            changed[:,loc] = (retained_w+delta*clip).bfloat16()[:,:len(gone)]
            if not changed[:,loc].isfinite().all() or len(set(loc.tolist()))!=len(gone):
                raise ValueError("The prior exact predictors could not be restored at their registered physical locations")
            full[i] = changed
    return widths,straight,full,receipt


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    plan, training, previous = trial.freeze()
    lock = trial.REPORT/"plan.json"
    if trial.read(lock)!=plan or (trial.REPORT/"fit_schedule.json").exists():
        raise ValueError("Continuing requires the original unscored constrained fit lock")
    save(trial.REPORT/"template_recovery_receipt.json",{"protocol_sha256":sha256(lock),"wrapper_sha256":sha256(Path(__file__)),
         "scope":"Initial run ended during template replay before scoring the new fit. The original shortlisting and allocation "
                 "are already frozen. Read the physical ordered pairs from that ledger, replay its original identical FIT "
                 "coefficient and BF16 weight rule directly, and preserve the frozen new fit, gate, and optimizer."})
    with patch.object(trial,"replay_template",replay):
        trial.construct(plan,training,previous)
