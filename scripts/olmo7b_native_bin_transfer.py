"""Replay fixed rank-14 bin and continuous arms across the already used phases."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import olmo7b_shared_rms_native_bins as trial

base,old=trial.base,trial.old
read,save,digest=trial.read,trial.save,trial.digest
REPORT=trial.REPORT


@torch.inference_mode()
def run(plan,device):
    fit=read(REPORT/"fit_selection.json")
    outcome=read(REPORT/"outcome.json")
    audit=read(REPORT/"physical_audit.json")
    if outcome["independent_opened"]:
        raise ValueError("This closed-FIT diagnostic keeps the independent data sealed")
    owner=Path(audit["checkpoint"])
    parent=base.shared.load_packed(plan["parent"],device)
    cold=base.load_shared(owner,device)
    chosen=fit["written_depths"]
    for depth in chosen:
        layer=cold.model.layers[depth].self_attn
        q,k=layer.q_proj,layer.k_proj
        if q.basis.weight is not k.basis.weight:
            raise ValueError("Cold load did not preserve shared basis identity")
        if any(p.active.untyped_storage().nbytes()!=p.active.numel()*p.active.element_size() for p in (q,k)):
            raise ValueError("The cold deployment retained a removed projection row")
    states={k:trial.collect(parent,plan[k],chosen) for k in ("calibration","screen","fit")}
    counts={d:sum(row["domain"]==d for row in plan["calibration"]) for d in old.DOMAINS}
    weight=[.5/counts[row["domain"]] for row in plan["calibration"]]
    slices={}
    for i in chosen:
        control,_=base.fit_layer(parent,i,states["calibration"][i],weight)
        paired={}
        layer=cold.model.layers[i].self_attn
        basis=layer.q_proj.basis.weight
        if not torch.equal(control[0].view(torch.int16),basis.view(torch.int16)):
            raise ValueError("The matched continuous arm uses another basis")
        for side in trial.SIDES:
            m=getattr(layer,side+"_proj")
            paired[side]=(m.diagonal,m.mix)
        record={}
        for part,data in states.items():
            hidden=[h.to(device) for h in data.pop(i)]
            record[part]={"continuous":trial.screen(parent,i,control,hidden),
                          "bin":trial.screen(parent,i,(basis,paired),hidden)}
        slices[i]=record
    summary={}
    for phase in states:
        measurements={g:[r[phase][g] for r in slices.values()] for g in ("continuous","bin")}
        summary[phase]={g:{
            "mean_both_active_bits_and_fp32_variance_exact":float(np.mean([v["mean_exact_token_fraction"] for v in rows])),
            "mean_both_carriers_bitwise_exact":float(np.mean([p["carrier_exact"] for v in rows for p in v["pages"]])),
            "worst_both_active_bits_and_fp32_variance_exact":min(v["worst_exact_token_fraction"] for v in rows),
            "worst_variance_p90":max(v["worst_variance_p90"] for v in rows)}
            for g,rows in measurements.items()}
    with old.olmo_layer_rope(parent),old.olmo_layer_rope(cold):
        gold,_=old.baseline(parent,plan["fit"],False)
        docs=old.measure(cold,plan["fit"],gold,{},{},{})
    original=fit["native"][str(fit["winner"])]["documents"]
    difference={f:max(abs(v[f]-original[k][f]) for k,v in docs.items()) for f in ("nll_delta_nats","kl_nats")}
    save(REPORT/"native_transfer_diagnostic.json",{
        "fit_sha256":digest(REPORT/"fit_selection.json"),"model_sha256":audit["model_sha256"],
        "physical_fit_exact":docs==original,"max_cold_fit_difference":difference,"phases":summary,
        "per_layer_source_matched":slices,"physical_resident_shared_bases":len(chosen),
        "purpose":"Posthoc comparison on already used train-side inputs. No candidate selection or independent scoring."})
    print("Native bin cold FIT and transfer",docs==original,summary,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",type=int,choices=(4,5),default=4)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    plan=trial.freeze()
    with (old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.object(base,"RANK",trial.RANK):
            run(plan,device)
