"""Measure conditional O projection error before and after existing BF16 rounding."""

from pathlib import Path
import json

from safetensors.torch import load_file
import torch
from torch.nn import functional as F

import score_qwen15b_bundle35_conditional_late_o as ex
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT=ex.REPORT/"projection_precision"
read=ex.read


@torch.inference_mode()
def split_precision(base,fit,targets):
    counts={}
    for d,_ in fit["11_original"]:
        counts[d]=counts.get(d,0)+1
    x,y=[],[]
    for (d,j),Z,Y,cond,local in ex.targets(fit):
        w=(Y.float().square().sum()*counts[d]).clamp_min(1e-20).sqrt()
        x.append(Z.float()/w);y.append(torch.cat((cond,local),dim=1)/w)
    A,T=torch.cat(x),torch.cat(y)
    scale=A.square().sum(0).clamp_min(1e-20).sqrt()
    U=A/scale
    gram=U.T@U
    gram=(gram+gram.T)*.5
    gram.diagonal().add_(ex.RIDGE)
    solve=(torch.cholesky_solve(U.T@T,torch.linalg.cholesky(gram))/scale[:,None]).T
    moves=[]
    for step in solve.split(base.shape[0]):
        size=(ex.CAP*base.float().norm(dim=0)/step.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
        step=step*size
        bf=(base.float()+step).bfloat16()
        moves.append((step,bf,bf.float()-base.float()))
    by={}
    for (d,j),X,Y,t0,t1 in ex.targets(targets):
        baseline=F.linear(X[None],base)[0]
        if not torch.equal(baseline.view(torch.int16),Y.view(torch.int16)):
            raise ValueError("Replay does not reproduce the unmodified actual BF16 O output")
        original_output_norm=Y.float().square().sum().clamp_min(1e-20)
        values={}
        for tag,t,(float_step,bf,rounded_step) in zip(("conditional","local"),(t0,t1),moves,strict=True):
            float_proxy=F.linear(X.float(),float_step)
            rounded_proxy=F.linear(X.float(),rounded_step)
            final=F.linear(X[None],bf)[0].float()-baseline.float()
            values[tag]={"unchanged_target_energy":float(t.square().sum()/original_output_norm),
                         "FP32_fitted_step_residual":float((t-float_proxy).square().sum()/original_output_norm),
                         "BF16_weight_round_only_residual":float((t-rounded_proxy).square().sum()/original_output_norm),
                         "actual_BF16_projection_residual":float((t-final).square().sum()/original_output_norm),
                         "FP32_prediction_vs_BF16_quantized_weight_L2_rel":float((rounded_proxy-float_proxy).norm()/float_proxy.norm().clamp_min(1e-20)),
                         "BF16_weight_FP32_output_vs_BF16_native_L2_rel":float((final-rounded_proxy).norm()/rounded_proxy.norm().clamp_min(1e-20))}
        by[f"{d}:{j}"]=values
    return moves,by


def ratios(details):
    out={}
    for role in ("conditional","local"):
        rows=[v[role] for v in details.values()]
        total=sum(x["unchanged_target_energy"] for x in rows)
        out[role]={k:sum(x[k] for x in rows)/total for k in ("FP32_fitted_step_residual",
                   "BF16_weight_round_only_residual","actual_BF16_projection_residual")}
    return out


def run():
    path=ex.REPORT/"plan.json"
    plan=read(path)
    checkpoint=read(ex.REPORT/"construction.json")
    REPORT.mkdir(exist_ok=True)
    lock=REPORT/"protocol.json"
    protocol={"source_sha256":{str(p):sha256(p) for p in (Path(__file__),Path(ex.__file__),path,
              ex.REPORT/"fit_schedule.json",ex.REPORT/"construction.json")},
              "scope":"Only the existing unlabeled 36 FIT and 14 mechanism probe windows. No result in this branch "
                      "affects frozen learned coefficients, candidate choice or normal scoring. Compare the fixed "
                      "continuous clipped update, the exact rounded BF16 weights with FP32 projection, and the "
                      "normal BF16 native projection, against the same unchanged-BF16 reference target."}
    if lock.exists() and read(lock)!=protocol:
        raise ValueError("Immutable physics decomposition protocol changed")
    if not lock.exists():
        save(lock,protocol)
    model=ex.OLD.value_loader.load_qwen_rank128_compact_value(plan["parent_3p1762"]["path"],ex.DEV,ex.SOURCE.STATE)
    qk={i:(layer.self_attn.q_proj,layer.self_attn.k_proj) for i,layer in enumerate(model.model.layers)}
    O=model.model.layers[ex.LATE].self_attn.o_proj.weight.detach()
    masks=ex.roles(plan)
    fit=ex.collection(model,qk,masks,ex.VALUES.sequence_inputs(plan["data"]["fit"]))
    general=ex.collection(model,qk,masks,ex.VALUES.sequence_inputs(plan["data"]["mechanism_probe"]))
    moves,known=split_precision(O,fit,fit)
    other,novel=split_precision(O,fit,general)
    key=checkpoint["only_changed_tensor"]
    persisted=load_file(Path(checkpoint["path"])/"model.safetensors",device=ex.DEV)[key]
    local=load_file(ex.REPORT/"local_same_capacity_control.safetensors",device=ex.DEV)["o_proj.weight"]
    check=all(torch.equal(a.view(torch.int16),b.view(torch.int16)) and torch.equal(b.view(torch.int16),c.view(torch.int16))
              for (_,a,_),(_,b,_),c in zip(moves,other,(persisted,local),strict=True))
    if not check:
        raise ValueError("Precision decomposition did not exactly reproduce the already published O weights")
    result={"protocol_sha256":sha256(lock),"both_frozen_O_weights_rerun_bitwise":True,
            "unaltered_native_O_replayed_bitwise_on_all_positions":True,
            "residual_energy_relative_to_no_repair":{k:ratios(v) for k,v in (("FIT",known),("independent_mechanism",novel))},
            "details":{"FIT":known,"independent_mechanism":novel}}
    save(REPORT/"summary.json",result)
    print(json.dumps(result["residual_energy_relative_to_no_repair"],indent=2))


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
