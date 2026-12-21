"""Compare a frozen language-VJP checkpoint with its native denominator-only intervention."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import olmo7b_shared_rms_language as experiment

base, old=experiment.base,experiment.old
read, save, digest=experiment.read,experiment.save,experiment.digest
REPORT=experiment.REPORT


class OnlyDenominator(torch.nn.Module):
    def __init__(self, prior, candidate):
        super().__init__()
        self.prior=prior
        self.candidate=candidate

    def forward(self,x):
        original=self.prior(x)
        other=self.candidate(x)
        original[...,self.prior.energy_slot]=other[...,self.candidate.energy_slot]
        return original


def correlate(x,y):
    if len(x)<2 or np.std(x)==0 or np.std(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def predict(parent,candidate,plan,depths):
    device=parent.device
    parent.requires_grad_(False)
    gates,changes,rounding={},{},{}
    def input_hook(layer,_,kwargs,depth):
        hidden=kwargs["hidden_states"].detach()
        cb=candidate.model.layers[depth].self_attn
        with torch.no_grad():
            for side in experiment.SIDES:
                from_projection=getattr(layer,side+"_proj")
                old_raw=from_projection(hidden)
                new_raw=getattr(cb,side+"_proj")(hidden)
                epsilon=getattr(layer,side+"_norm").epsilon
                old_var=old_raw.float().square().mean(-1)+epsilon
                new_var=new_raw.float().square().mean(-1)+epsilon
                changes[depth,side]=(new_var/old_var).log().flatten()
                old_active=old_raw.index_select(-1,from_projection.keep).view(torch.int16)
                new_active=new_raw.index_select(-1,from_projection.keep).view(torch.int16)
                rounding[depth,side]=(int((old_active!=new_active).sum()),old_active.numel())
    def response(_,__,value,key):
        return (value.float()*torch.exp(-.5*gates[key])[None,:,None]).to(value.dtype)
    records={}
    with old.olmo_layer_rope(parent),ExitStack() as scope:
        for i in depths:
            layer=parent.model.layers[i].self_attn
            h=layer.register_forward_pre_hook(lambda m,a,k,i=i:input_hook(m,a,k,i),with_kwargs=True)
            scope.callback(h.remove)
            for side in experiment.SIDES:
                h=getattr(layer,side+"_norm").register_forward_hook(lambda m,a,y,key=(i,side):response(m,a,y,key))
                scope.callback(h.remove)
        for doc in plan["fit"]:
            ids=torch.tensor(doc["ids"], device=device)
            mid=(len(ids)-1)//2
            gates={(i,side):torch.zeros(len(ids)-1,device=device,requires_grad=True)
                   for i in depths for side in experiment.SIDES}
            logits=parent(input_ids=ids[:-1][None],use_cache=False).logits[0,mid:].float()
            nll=F.cross_entropy(logits,ids[mid+1:])
            jacobian=torch.autograd.grad(nll,tuple(gates.values()))
            parts={f"{i}/{s}":float((g*changes[i,s]).sum()) for (i,s),g in zip(gates,jacobian,strict=True)}
            records[doc["id"]]={"domain":doc["domain"],"predicted_nll_delta":sum(parts.values()),
                                "by_depth_and_side":parts,
                                "changed_bf16_active":sum(a for a,_ in rounding.values()),
                                "measured_bf16_active":sum(b for _,b in rounding.values())}
    return records


def run(plan,device):
    setup=read(REPORT/"fit_selection.json")
    physical=read(REPORT/"physical_audit.json")
    phase=read(REPORT/"outcome.json")
    if phase["independent_opened"]:
        raise ValueError("This closed-FIT diagnostic does not use independent inputs")
    parent=base.shared.load_packed(plan["parent"],device)
    candidate=base.load_shared(Path(physical["checkpoint"]),device)
    depths=setup["written_depths"]
    predictions=predict(parent,candidate,plan,depths)
    with torch.inference_mode(),old.olmo_layer_rope(parent),old.olmo_layer_rope(candidate):
        baseline,_=old.baseline(parent,plan["fit"],False)
        real=old.measure(candidate,plan["fit"],baseline,{},{},{})
        with ExitStack() as scope:
            for depth in depths:
                p=parent.model.layers[depth].self_attn
                q=candidate.model.layers[depth].self_attn
                for side in experiment.SIDES:
                    attr=side+"_proj"
                    scope.enter_context(patch.object(p,attr,OnlyDenominator(getattr(p,attr),getattr(q,attr))))
            counterfactual=old.measure(parent,plan["fit"],baseline,{},{},{})
    old_fit=setup["native"][str(setup["winner"])]["documents"]
    summary={}
    for domain in old.DOMAINS:
        ids=[key for key,value in real.items() if value["domain"]==domain]
        predicted=np.array([predictions[i]["predicted_nll_delta"] for i in ids])
        actual=np.array([real[i]["nll_delta_nats"] for i in ids])
        denominator=np.array([counterfactual[i]["nll_delta_nats"] for i in ids])
        summary[domain]={"predicted_mean_nll":float(predicted.mean()),"physical_mean_nll":float(actual.mean()),
                         "denominator_only_mean_nll":float(denominator.mean()),
                         "prediction_physical_correlation":correlate(predicted,actual),
                         "prediction_denominator_correlation":correlate(predicted,denominator),
                         "prediction_physical_sign_matches":int((np.sign(predicted)==np.sign(actual)).sum()),
                         "documents":len(ids),"physical_denominator_max_delta":float(np.abs(actual-denominator).max())}
    result={"model_sha256":physical["model_sha256"],"fit_sha256":digest(REPORT/"fit_selection.json"),
            "cold_physical_scores_match_fit":real==old_fit,"depths":depths,"summary":summary,
            "closed_fit":{"first_order":predictions,"physical":real,"only_denominator":counterfactual},
            "use":"Posthoc signal-transfer and BF16 activity diagnostic. No newly selected candidate."}
    save(REPORT/"language_transfer_diagnostic.json",result)
    print(summary,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",type=int,choices=(5,6,3),default=5)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    with (old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(experiment.freeze(),device)
