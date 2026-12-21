"""Decompose the already closed coupled-RMS run on fixed causal attention edges."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import olmo7b_shared_rms_joint_errors as experiment

base=experiment.base
old=experiment.old
read,save,digest=experiment.read,experiment.save,experiment.digest
REPORT=experiment.REPORT


def capture(model, windows, depths, calibration=False):
    values={i:[] for i in depths}
    def take(_, __, kwargs, i):
        h=kwargs["hidden_states"]
        cos,sin=kwargs["position_embeddings"]
        values[i].append((h.cpu(),cos.cpu(),sin.cpu()))
    with ExitStack() as scopes,old.olmo_layer_rope(model):
        for i in depths:
            layer=model.model.layers[i].self_attn
            hook=layer.register_forward_pre_hook(lambda m,a,k,i=i:take(m,a,k,i),with_kwargs=True)
            scopes.callback(hook.remove)
        for row in windows:
            ids=row["ids"][:512] if calibration else row["ids"]
            model.model(input_ids=torch.tensor([ids],device=model.device),use_cache=False)
    return values


def contribution(page, detail):
    _,error=experiment.rhs_features(page,detail)
    probability=page["probability"]
    weight=probability.sqrt()
    score=page["score"]
    q=error[0][page["query"]][None,:,None]*score
    k=error[1][page["key"]]*score
    q=(q-(probability*q).sum(-1,keepdim=True))*weight
    k=(k-(probability*k).sum(-1,keepdim=True))*weight
    vq=float(q.square().sum(-1).mean())
    vk=float(k.square().sum(-1).mean())
    cross=float((2*q*k).sum(-1).mean())
    total=float((q+k).square().sum(-1).mean())
    return {"q_variance":vq,"k_variance":vk,"twice_covariance":cross,"joint_variance":total,
            "worst_q_denominator_logerror_p95":float(torch.quantile(error[0].abs(),.95)),
            "worst_k_denominator_logerror_p95":float(torch.quantile(error[1].abs(),.95))}


def means(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}


@torch.inference_mode()
def run(plan,device):
    evidence=read(REPORT/"fit_selection.json")
    audit=read(REPORT/"physical_audit.json")
    decision=read(REPORT/"outcome.json")
    if not decision["independent_opened"] or decision["archive_pass"]:
        raise ValueError("This diagnostic requires a closed, rejected independent run")
    depth=evidence["written_depths"]
    model=base.shared.load_packed(plan["parent"],device)
    raw_train=capture(model,plan["calibration"],depth,calibration=True)
    raw_fit=capture(model,plan["fit"],depth)
    raw_check=capture(model,plan["check"],depth)
    weights=[.5/sum(r["domain"]==w["domain"] for r in plan["calibration"]) for w in plan["calibration"]]
    output={part:[] for part in ("fit","check")}
    with safe_open(Path(audit["checkpoint"])/"model.safetensors",framework="pt") as state:
        for i in depth:
            rank12, _=base.fit_layer(model,i,[x[0] for x in raw_train[i]],weights)
            reference,control=rank12
            basis=state.get_tensor(f"shared_qk_rms.{i}.basis").to(device)
            if not torch.equal(basis.view(torch.int16),reference.view(torch.int16)):
                raise ValueError("This counterfactual must share the exact frozen basis")
            paired={}
            for side in base.SIDES:
                key=f"model.layers.{i}.self_attn.{side}_proj.weight"
                diagonal=state.get_tensor(key)[-1].to(device)
                matrix=state.get_tensor(f"shared_qk_rms.{i}.{side}_mix").to(device)
                paired[side]=(diagonal,matrix)
            attn=model.model.layers[i].self_attn
            for part,blocks in (("fit",raw_fit),("check",raw_check)):
                for window,block in zip(plan[part],blocks[i],strict=True):
                    page=experiment.prep(attn,block,basis,device)
                    output[part].append({"id":window["id"],"domain":window["domain"],"depth":i,
                                         "control":contribution(page,control),"coupled":contribution(page,paired)})
    summary={}
    for part,rows in output.items():
        summary[part]={dom:{name:means([r[name] for r in rows if r["domain"]==dom])
                            for name in ("control","coupled")} for dom in old.DOMAINS}
    result={"purpose":"Posthoc matched fixed-layer, fixed-basis diagnostic only. No selection or quality change.",
            "fit_sha256":digest(REPORT/"fit_selection.json"),"independent_sha256":digest(REPORT/"archive_check.json"),
            "model_sha256":audit["model_sha256"],"depths":depth,"summary":summary,"local_pages":output}
    save(REPORT/"joint_error_diagnostic.json",result)
    print(summary,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",type=int,choices=(4,5),default=5)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    d=torch.device("cuda",args.device)
    torch.cuda.set_device(d)
    with (old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(experiment.freeze(),d)
