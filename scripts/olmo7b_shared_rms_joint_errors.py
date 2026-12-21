"""Fit shared Q/K RMS mixers against coupled errors on actual native attention edges."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

import olmo7b_shared_rms_basis as base

old=base.old
read, save, digest=base.read,base.save,base.digest
REPORT=base.REPORT.with_name("shared_qk_rms_joint_errors")
WORK=base.WORK.with_name(REPORT.name)
OUT=WORK/"rank384_shared_qk_rms12_joint_errors"
HEADS=(0,5,11,17,23,29)
QUERY=12
KEYS=12
RIDGE=.02
FRACTION_LIMIT=.20
STEPS=2
DOSES=(4,8,12)
SIDES=("q","k")


def freeze():
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    file=REPORT/"protocol.json"
    if file.exists():
        plan=read(file)
        if any(digest(Path(p))!=h for p,h in plan["pins"].items()):
            raise ValueError("A frozen coupled RMS input changed")
        return plan
    with patch.multiple(base,REPORT=WORK/"new_inputs",WORK=WORK/"source_corpus"):
        parent=base.freeze()
    trace=(Path(__file__),Path(base.__file__),WORK/"new_inputs/protocol.json",base.REPORT/"outcome.json")
    plan={k:parent[k] for k in ("calibration","fit","check","parent","parent_sha256","parameters","fit_bounds","check_bounds")}
    plan|={"pins":{str(p):digest(p) for p in trace},"rank":base.RANK,"doses":list(DOSES),
           "ridge":RIDGE,"updates":STEPS,"mixing_step_limit":FRACTION_LIMIT,
           "edge_heads":list(HEADS),"queries_per_page":QUERY,"keys_per_query":KEYS,
           "design":"For each layer learn a joint rank-twelve basis on fresh calibration and keep its original "
                    "weight-space diagonal residual. Fit the two eight-by-twelve mixers and two diagonal energy "
                    "multipliers jointly using two fixed linearized steps. Each sampled native head/query selects "
                    "its twelve highest-probability causal keys. The centered native logit error combines query "
                    "and key relative log RMS-squared errors, weighted by their true attention probability. "
                    "Regularize with per-side normalized variance and ridge, bound mix displacement and diagonal "
                    "dose, and use original BF16 kernels for each state. Compare native prefixes of four, eight "
                    "and twelve ranked coupled layers and the uncorrected basis at the same eight depths. "
                    "Apply unchanged native FIT and independent noninferiority gates. The experimental original "
                    "language and utility gates are only eligible after the independent check passes."}
    save(file,plan)
    return plan


@torch.inference_mode()
def capture(model,windows):
    data={i:[] for i in range(32)}
    def save_page(layer,_,kwargs,depth):
        h=kwargs["hidden_states"]
        cos,sin=kwargs["position_embeddings"]
        data[depth].append((h.cpu(),cos.cpu(),sin.cpu()))
    with ExitStack() as scope,old.olmo_layer_rope(model):
        for i,layer in enumerate(model.model.layers):
            hook=layer.self_attn.register_forward_pre_hook(
                lambda m,a,kw,i=i:save_page(m,a,kw,i),with_kwargs=True)
            scope.callback(hook.remove)
        for row in windows:
            ids=torch.tensor([row["ids"][:512]],device=model.device)
            model.model(input_ids=ids,use_cache=False)
    return data


def prep(attn,input_page,basis,device):
    hidden,cos,sin=[t.to(device) for t in input_page]
    raw=[getattr(attn,side+"_proj")(hidden) for side in SIDES]
    def normalized(value,side):
        z=getattr(attn,side+"_norm")(value).view(1,hidden.shape[1],32,128)
        return z.transpose(1,2)
    q,k=apply_rotary_pos_emb(*(normalized(v,s) for s,v in zip(SIDES,raw,strict=True)),cos,sin)
    indices=torch.linspace(hidden.shape[1]//2,hidden.shape[1]-1,QUERY,device=device).long()
    heads=torch.tensor(HEADS,device=device)
    score=(q[0,heads][:,indices].float()@k[0,heads].float().mT)*attn.scaling
    horizon=torch.arange(hidden.shape[1],device=device)[None]
    allowed=horizon<=indices[:,None]
    width=getattr(attn,"sliding_window",None)
    if width is not None:
        allowed&=horizon>indices[:,None]-width
    probability=score.masked_fill(~allowed,-torch.inf).softmax(-1)
    weight,key=probability.topk(KEYS,dim=-1)
    probability=weight/weight.sum(-1,keepdim=True).clamp_min(1e-15)
    edges=score.gather(-1,key)
    total=[x[0].float().square().sum(-1) for x in raw]
    active=[]
    for side in SIDES:
        mod=getattr(attn,side+"_proj")
        live=F.linear(hidden,mod.weight[:-9])[0]
        active.append(live.float().square().sum(-1))
    return {"z":F.linear(hidden,basis)[0],"hidden_squared":hidden[0].float().square(),
            "target":total,"active":active,"query":indices,"key":key,"probability":probability,"score":edges}


def rhs_features(page,detail):
    blocks, errors = [], []
    for side,total,active in zip(SIDES,page["target"],page["active"],strict=True):
        diagonal,mixing=detail[side]
        z=page["z"]
        mixed=F.linear(z,mixing).float()
        d=page["hidden_squared"]@diagonal.float().square()
        energy=d+mixed.square().sum(-1)
        new=active+energy.sqrt().bfloat16().float().square()
        denominator=new.clamp_min(1e-12)
        derivatives=(2*mixed[...,None]*z.float()[:,None,:]).flatten(1)/denominator[:,None]
        blocks.append(torch.cat((derivatives,(d/denominator)[:,None]),dim=-1))
        errors.append((denominator/total.clamp_min(1e-12)).log())
    return blocks,errors


def joint_rows(page,blocks,error):
    q=page["query"]
    k=page["key"]
    probability=page["probability"]
    score=page["score"]
    q_block=blocks[0][q][None,:,None,:].expand(k.shape+(blocks[0].shape[-1],))
    edge=torch.cat((q_block,blocks[1][k]),dim=-1)*score[...,None]
    response=(error[0][q][None,:,None]+error[1][k])*score
    norm=probability.sqrt()
    centered=(edge-(probability[...,None]*edge).sum(-2,keepdim=True))*norm[...,None]
    y=(response-(probability*response).sum(-1,keepdim=True))*norm
    return centered.flatten(0,2),y.flatten()


def page_geometry(pages,detail):
    pair=[]
    for page in pages:
        x,e=rhs_features(page,detail)
        _,joint=joint_rows(page,x,e)
        z=joint.reshape(len(HEADS),QUERY,KEYS).square().sum(-1).sqrt()
        rq,rk=(a[page["query"]] for a in e)
        corr=float(((rq-rq.mean())*(rk-rk.mean())).mean()/
                   ((rq-rq.mean()).square().mean()*(rk-rk.mean()).square().mean()).sqrt().clamp_min(1e-18))
        pair.append({"attention_scale_rmse":float(z.square().mean().sqrt()),
                     "attention_scale_query_p95":float(torch.quantile(z.flatten(),.95)),
                     "q_log_variance_abs_p95":float(torch.quantile(e[0].abs(),.95)),
                     "k_log_variance_abs_p95":float(torch.quantile(e[1].abs(),.95)),
                     "query_position_qk_error_correlation":corr})
    return {"pages":pair,"mean_attention_scale_rmse":float(np.mean([v["attention_scale_rmse"] for v in pair])),
            "worst_attention_scale_query_p95":max(v["attention_scale_query_p95"] for v in pair),
            "worst_side_log_variance_p95":max(max(v["q_log_variance_abs_p95"],v["k_log_variance_abs_p95"]) for v in pair)}


def bounded_update(pages,rough,weights):
    current={s:(d.contiguous(),m.contiguous()) for s,(d,m) in rough.items()}
    size=8*base.RANK+1
    for _ in range(STEPS):
        xs,ys=[],[]
        for page,weight in zip(pages,weights,strict=True):
            x,err=rhs_features(page,current)
            edge,ye=joint_rows(page,x,err)
            side=torch.block_diag(*x)
            response=torch.cat(err)
            edge_weight=(.75*weight/(len(HEADS)*QUERY))**.5
            side_weight=(.25*weight/len(response))**.5
            xs.extend((edge*edge_weight,side*side_weight))
            ys.extend((ye*edge_weight,response*side_weight))
        matrix=torch.cat(xs).double()
        target=torch.cat(ys).double()
        gram=matrix.mT@matrix
        ridge=RIDGE*gram.diag().mean().clamp_min(1e-18)
        delta=torch.linalg.solve(gram+torch.eye(2*size,device=gram.device)*ridge,-matrix.mT@target)
        new={}
        for side,update in zip(SIDES,delta.split(size),strict=True):
            diagonal,mix=current[side]
            change=update[:-1].reshape_as(mix).float()
            bound=FRACTION_LIMIT*rough[side][1].float().norm()/change.norm().clamp_min(1e-18)
            step=(change*bound.clamp_max(1.)*.75)
            corrected=(mix.float()+step).bfloat16().contiguous()
            scaled=(diagonal.float()*(1+.75*update[-1].float().clamp(-.04,.04)).sqrt()).bfloat16()
            new[side]=(scaled,corrected)
        current=new
    return current


@torch.inference_mode()
def fit(plan,device):
    parent=Path(plan["parent"])
    if digest(parent/"model.safetensors")!=plan["parent_sha256"]:
        raise ValueError("Shared RMS input changed")
    model=base.shared.load_packed(parent,device)
    inputs=capture(model,plan["calibration"])
    counts={d:sum(r["domain"]==d for r in plan["calibration"]) for d in old.DOMAINS}
    weights=[.5/counts[r["domain"]] for r in plan["calibration"]]
    control,joint,diagnostic={},{},{}
    for i in range(32):
        data=inputs.pop(i)
        (basis,rough),residual=base.fit_layer(model,i,[x[0] for x in data],weights)
        rough={s:(d.contiguous(),m.contiguous()) for s,(d,m) in rough.items()}
        attn=model.model.layers[i].self_attn
        pages=[prep(attn,x,basis,device) for x in data]
        corrected=bounded_update(pages,rough,weights)
        a,b=page_geometry(pages,rough),page_geometry(pages,corrected)
        control[i]=(basis,rough)
        joint[i]=(basis,corrected)
        diagnostic[i]={"prior":a,"joint":b,"initial_joint_sample_covariance_residual":residual}
    ranked=sorted(diagnostic,key=lambda i:(diagnostic[i]["joint"]["worst_attention_scale_query_p95"],
                                          diagnostic[i]["joint"]["worst_side_log_variance_p95"],i))
    metrics={}
    with old.olmo_layer_rope(model):
        gold,_=old.baseline(model,plan["fit"],False)
        for count in DOSES:
            with base.install(model,joint,ranked[:count]):
                docs=old.measure(model,plan["fit"],gold,{},{},{})
            metrics[count]=base.quality(docs,plan)
            print("Coupled RMS native FIT",count,ranked[:count],metrics[count]["admissible"],metrics[count]["domains"],flush=True)
        with base.install(model,control,ranked[:8]):
            baseline=base.quality(old.measure(model,plan["fit"],gold,{},{},{}),plan)
    acceptable=[k for k,v in metrics.items() if v["admissible"]]
    winner=max(acceptable) if acceptable else min(metrics,key=lambda k:(metrics[k]["risk"],k))
    written=ranked[:winner]
    evidence={"protocol_sha256":digest(REPORT/"protocol.json"),"local":diagnostic,"local_ranking":ranked,
              "winner":winner,"written_depths":written,"admitted":bool(acceptable),"native":metrics,
              "control_rank12_at_same_eight_depths":baseline,
              "control_depths":ranked[:8]}
    save(REPORT/"fit_selection.json",evidence)
    return evidence,{i:(joint[i][0].cpu().contiguous(),
                        {s:(d.cpu().contiguous(),m.cpu().contiguous()) for s,(d,m) in joint[i][1].items()})
                     for i in written}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit"))
    parser.add_argument("--device",type=int,choices=(4,5),default=5)
    args=parser.parse_args()
    plan=freeze()
    if args.stage=="freeze":
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    with (old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (REPORT/"outcome.json").exists():
            return
        evidence, bank=fit(plan,device)
        gc.collect()
        torch.cuda.empty_cache()
        with patch.multiple(base,REPORT=REPORT,WORK=WORK,OUT=OUT):
            audit=base.export(plan,bank)
            accepted=base.qualify(plan,evidence,bank,audit,device)
        save(REPORT/"outcome.json",{"native_fit_pass":evidence["admitted"],"archive_pass":accepted,
                                    "independent_opened":evidence["admitted"],"original_opened":False,
                                    "eligible_for_original":accepted,"physical_parameters":audit["physical_parameters"]})


if __name__=="__main__":
    main()
