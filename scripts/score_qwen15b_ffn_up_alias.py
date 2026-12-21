"""Fit a few retained-row aliases without deleting any Qwen SwiGLU channels."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from safetensors.torch import load_file,safe_open,save_file
from tokenizers import Tokenizer
import torch

import score_qwen15b_sparse_down_closed_form as prior
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_ffn_up_alias import INDICES,install_for_test,load_ffn_up_alias
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value

REPORT=prior.REPORT.with_name("qwen15b_rank128_ffn_up_alias")
WORK=prior.WORK.with_name(REPORT.name)
SPARSE,SOURCE,OLD=prior.sparse,prior.sparse.SOURCE,prior.sparse.OLD
READOUT,VALUES=prior.READOUT,prior.VALUES
DEVICE="cuda:7"
LAYERS=tuple(range(3,25))
N=192
PARENTS=16
SHORTLIST=96
HIDDEN=1536
TAIL=64
WEIGHT_PRIOR=.2
RIDGE=.01
ARM,CONTROL="learned_up_alias","same_mask_zero_up"
EXTRA=N*(HIDDEN-PARENTS)
read=prior.read


def freeze():
    _,inputs,_,counts=SPARSE.DEPTH.prior.calibration.inputs()
    marker=REPORT/"plan.json"
    if marker.exists():
        lock=read(marker)
        for p,key in lock["source_sha256"].items():
            if sha256(Path(p))!=key:
                raise ValueError(f"Frozen source changed {p}")
        return lock,inputs
    previous=read(prior.REPORT/"plan.json")
    base=read(OLD.EXCHANGE.REPORT/"construction.json")
    q=OLD.EXCHANGE.REPORT/"qualification_receipt.json"
    if read(q)["qualification"]!="pass" or counts["fit"]!=3584 or previous["start"]!=base:
        raise ValueError("This alias route needs the frozen qualified checkpoint and closed FIT")
    p=Path(base["path"])
    token=Tokenizer.from_file(str(p/"tokenizer.json"))
    with patch.object(prior,"REPORT",REPORT):
        fresh,exclusions,refs=prior.new_cohort(token,inputs)
    assets={Path(__file__),Path("src/drydistill/qwen_ffn_up_alias.py"),Path(prior.__file__),Path(READOUT.__file__),
            q,prior.REPORT/"plan.json", OLD.EXCHANGE.REPORT/"construction.json",*refs}
    lock={**{k:previous[k] for k in ("start","teacher","teacher_parameters")},
          "parameters":base["parameters"]-EXTRA,"additional_removed_BF16_parameters":EXTRA,
          "data":{"fit":previous["data"]["fit"],"blind":fresh},"registry_exclusions":exclusions,
          "source_sha256":{str(p):sha256(p) for p in sorted(assets)},
          "device":DEVICE,"affected_layers_one_based":[i+1 for i in LAYERS],"parents_per_alias":PARENTS,
          "true_alias_rows":N,"fit_input_tokens":counts["fit"],"fit_internal_tail":640,
          "selection":"Use equal-domain and equal-document tokens on registered FIT only. Per layer shortlist "
                      "96 low worst-domain real squared SwiGLU response times downstream column squared norm. "
                      "For each shortlisted donor, find the 16 strongest gate-weighted correlation parent channels "
                      "outside the entire donor shortlist. Fit real up responses with gate-weighted ridge, mixing "
                      "20% scale-matched original weight Gram and 1% ridge to retain weight-space geometry. Round "
                      "to BF16. Rank by worst-domain measured native gate-times-up residual on held-last-64 of the "
                      "same declared FIT sequence, normalize by baseline domain layer response. If aliases exceed "
                      "zero risk in any FIT suffix domain, add the largest excess to the ranking score. Choose "
                      "uniform 8–9 donors per declared layer. Same-mask zero coefficients control has identical size.",
          "scope":"One fixed budget, original gate/down and all logical channels, attention and vocabulary. "
                  "Save up rows compactly and reconstruct only selected values from retained actual up activations.",
          "gate":"Unchanged new blind and original probe gates on 151936 ID softmax: .005 per-domain target "
                 "NLL, .002 equal-domain macro, .003 every-domain full KL. Continuations only if both pass."}
    save(marker,lock)
    return lock,inputs


@torch.inference_mode()
def capture(model,inputs):
    rows={i:{} for i in LAYERS}
    active=None
    with ExitStack() as hooks:
        def hook(i):
            def record(_,args):
                rows[i][active]=args[0][0].detach().contiguous()
            return record

        for i in LAYERS:
            hooks.enter_context(model.model.layers[i].mlp.register_forward_pre_hook(hook(i)))
        for d,v in inputs.items():
            for j,x in enumerate(v["fit"]):
                active=(d,j)
                model.model(input_ids=torch.tensor([x],device=DEVICE),use_cache=False)
    return rows


def aggregate(docs,values):
    groups=defaultdict(list)
    for (d,_),v in zip(docs,values,strict=True):
        groups[d].append(v)
    return {d:torch.stack(v).mean(0) for d,v in groups.items()}


@torch.inference_mode()
def fit_layer(m,docs,num):
    weight=m.up_proj.weight.float()
    activations=[(m.act_fn(m.gate_proj(x)),m.up_proj(x)) for x in docs.values()]
    d_energy=m.down_proj.weight.float().square().sum(0).clamp_min(1e-20)
    risks=aggregate(docs,[(g[:-TAIL].float()*u[:-TAIL].float()).square().mean(0)*d_energy for g,u in activations])
    study=torch.stack([p/p.mean() for p in risks.values()]).amax(0)
    possible=study.argsort(stable=True)[:SHORTLIST]
    keep=torch.ones(len(weight),dtype=torch.bool,device=DEVICE)
    keep[possible]=False
    lengths=defaultdict(int)
    for d,_ in docs: lengths[d]+=1
    gathered=[]
    for (d,_),(g,u) in zip(docs,activations,strict=True):
        count=len(g)-TAIL
        gathered.append((g[:count].float(),u[:count].float(),
                         torch.full((count,),1/(count*lengths[d]*len(lengths)),device=DEVICE)))
    gate,outputs,context_weights=(torch.cat(p) for p in zip(*gathered,strict=True))
    metric=gate[:,possible].square()*context_weights[:,None]
    want=outputs[:,possible]
    numerator=(metric*want).T @ outputs
    denom=metric.T @ outputs.square()
    similarities=numerator.abs()/denom.clamp_min(1e-15).sqrt()
    similarities[:,~keep]=-torch.inf
    parents=similarities.topk(PARENTS,dim=1).indices.sort(dim=1).values
    design=outputs[:,parents].permute(1,0,2).contiguous()*metric.T.clamp_min(0).sqrt()[:,:,None]
    desired=want.T*metric.T.clamp_min(0).sqrt()
    gram_context=design.mT @ design
    rhs_context=(design.mT @ desired[...,None]).squeeze(-1)
    parent_weights=weight[parents]
    gram_static=parent_weights @ parent_weights.mT
    rhs_static=(parent_weights @ weight[possible,:,None]).squeeze(-1)
    trace=lambda A:A.diagonal(dim1=-2,dim2=-1).mean(-1)
    scale=(trace(gram_context)/trace(gram_static).clamp_min(1e-20)).clamp_min(1e-20)
    gram=gram_context*(1-WEIGHT_PRIOR)+WEIGHT_PRIOR*scale[:,None,None]*gram_static
    rhs=rhs_context*(1-WEIGHT_PRIOR)+WEIGHT_PRIOR*scale[:,None]*rhs_static
    gram.diagonal(dim1=-2,dim2=-1).add_(RIDGE*trace(gram)[:,None])
    chol=torch.linalg.cholesky(gram)
    coefficients=torch.cholesky_solve(rhs[...,None],chol).squeeze(-1).to(torch.bfloat16)
    direct,alias,train=[],[],[]
    for g,u in activations:
        actual=u[:,possible].float()
        g_factor=g[:,possible].float()
        estimated=(u[:,parents].float()*coefficients[None].float()).sum(-1).to(torch.bfloat16).float()
        orig=(actual*g_factor).square()
        new=((estimated-actual)*g_factor).square()
        ref=(g.float()*u.float()).square().mean(0) @ d_energy
        pay=d_energy[possible]/ref.clamp_min(1e-20)
        direct.append(orig[-TAIL:].mean(0)*pay)
        alias.append(new[-TAIL:].mean(0)*pay)
        train.append(new[:-TAIL].mean(0)*pay)
    unfit=torch.stack(list(aggregate(docs,direct).values()))
    repaired=torch.stack(list(aggregate(docs,alias).values()))
    fit=torch.stack(list(aggregate(docs,train).values()))
    score=repaired.amax(0)+torch.clamp_min(repaired-unfit,0).amax(0)
    chosen=score.argsort(stable=True)[:num]
    chosen=chosen[possible[chosen].argsort()]
    stats={"candidate_channels":len(possible),"selected":num,
           "fit_max_normalized_alias_residual":float(fit[:,chosen].sum(-1).max()),
           "suffix_residual_to_zero_ratio_by_domain":{
               d:float(repaired[k,chosen].sum()/unfit[k,chosen].sum())
               for k,d in enumerate(aggregate(docs,direct))},
           "suffix_domain_documents":dict(lengths),"norm_coefficients_max_l2":float(coefficients[chosen].float().norm(dim=-1).max()),
           "min_cholesky_diag":float(chol.diagonal(dim1=-2,dim2=-1).min())}
    if not bool(torch.isfinite(score).all()):
        raise ValueError("Nonfinite physical up alias score")
    return possible[chosen],parents[chosen],coefficients[chosen],stats


def export(plan, selected, arm):
    start=Path(plan["start"]["path"])
    folder=WORK/arm
    folder.mkdir(exist_ok=True)
    original=load_file(start/"model.safetensors")
    state=dict(original)
    map_={}
    changes=set()
    for i,(targets,parents,module) in selected.items():
        prefix=f"model.layers.{i}.mlp."
        state[prefix+"up_proj.weight"]=module.up_proj.weight.cpu().contiguous()
        state[prefix+"up_coefficients"]=module.up_coefficients.cpu().contiguous()
        changes.update((prefix+"up_proj.weight",prefix+"up_coefficients"))
        map_[f"{i}/targets"]=targets.cpu().to(torch.int32)
        map_[f"{i}/parents"]=parents.cpu().to(torch.int32)
    if sum(x.numel() for x in original.values())-sum(x.numel() for x in state.values())!=EXTRA:
        raise ValueError("Physical up matrix count, including alias gains, differs from budget")
    save_file(state,folder/"model.safetensors",metadata={"format":"pt"})
    save_file(map_,folder/INDICES)
    for item in start.iterdir():
        if item.is_file() and item.name not in ("model.safetensors","config.json","mapping.json",SOURCE.MANIFEST):
            dest=folder/item.name
            if not dest.exists():
                dest.hardlink_to(item)
    save(folder/"config.json",read(start/"config.json")|{"ffn_up_alias":{"layers":list(LAYERS),"parents_per_row":PARENTS}})
    save(folder/"mapping.json",read(start/"mapping.json")|{"parameters":plan["parameters"]})
    index_files={name:sha256(folder/name) for name in (*SPARSE.DEPTH.prior.FILES,"vocabulary.safetensors")}
    save(folder/SOURCE.MANIFEST,read(start/SOURCE.MANIFEST)|{"parameters":plan["parameters"],
                                                           "tensor_and_mapping_sha256":index_files})
    with safe_open(folder/"model.safetensors",framework="pt",device="cpu") as check:
        if any(not check.get_tensor(key).view(torch.int16).equal(w.view(torch.int16)) for key,w in state.items()):
            raise ValueError("Exported independent BF16 tensor changed on readback")
    files=index_files|{name:sha256(folder/name) for name in (INDICES,SOURCE.MANIFEST)}
    return {"path":str(folder), "physical_parameters":plan["parameters"],"files":files,
            "directory_net_saved_bytes":sum(x.stat().st_size for x in start.iterdir() if x.is_file())-
                                        sum(x.stat().st_size for x in folder.iterdir() if x.is_file()),
            "changed_up_weight_count":len(selected),"untouched_body_tensors":len(original)-len(selected),
            "persistent_alias_coefficient_count":N*PARENTS,"explicit_indices_raw_bytes":sum(x.nbytes for x in map_.values())}


def native(device,arm=ARM):
    receipt=read(REPORT/"construction.json")["arms"][arm]
    path=Path(receipt["path"])
    for f,h in receipt["files"].items():
        if sha256(path/f)!=h:
            raise ValueError(f"Changed physical alias archive {path/f}")
    return load_ffn_up_alias(path,device,SOURCE.STATE)


@torch.inference_mode()
def run(plan,inputs):
    anchor=load_qwen_rank128_compact_value(plan["start"]["path"],DEVICE,SOURCE.STATE)
    start=monotonic()
    states=capture(anchor,inputs)
    arms={ARM:{},CONTROL:{}}
    receipt={}
    for position,i in enumerate(LAYERS):
        quota=N//len(LAYERS)+(position<N%len(LAYERS))
        mlp=anchor.model.layers[i].mlp
        targets,support,coef,layer_stats=fit_layer(mlp,states[i],quota)
        receipt[str(i+1)]=layer_stats|{"targets":targets.tolist(),"parents":support.tolist()}
        for role,values in ((ARM,coef),(CONTROL,torch.zeros_like(coef))):
            arms[role][i]=(targets,support,install_for_test(mlp,targets,support,values))
        print("BF16 fitted up aliases",i+1,quota,layer_stats["suffix_residual_to_zero_ratio_by_domain"],flush=True)
    del states
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"fit_only_seconds":monotonic()-start,
                                    "layer_risk_and_geometry":receipt})
    saved={role:export(plan,items,role) for role,items in arms.items()}
    save(REPORT/"construction.json",{"path":saved[ARM]["path"],"parameters":plan["parameters"],"arms":saved,
                                     "fit_sha256":sha256(REPORT/"fit_schedule.json")})
    if saved[ARM]["files"][INDICES]!=saved[CONTROL]["files"][INDICES]:
        raise ValueError("The matched physical zero control uses a different geometry")
    ready={a:native(DEVICE,a) for a in arms}
    ids=torch.tensor([inputs["web"]["fit"][0][:64]],device=DEVICE)
    witness={}
    for role,m in ready.items():
        with ExitStack() as stack:
            for i,(_,_,layer) in arms[role].items():
                stack.enter_context(patch.object(anchor.model.layers[i],"mlp",layer))
            left=anchor(input_ids=ids,use_cache=True)
        right=m(input_ids=ids,use_cache=True)
        p=sum(x.numel() for x in m.parameters())
        good=left.logits.view(torch.int16).equal(right.logits.view(torch.int16))
        cache=all(x.view(torch.int16).equal(y.view(torch.int16))
                  for a,b in zip(left.past_key_values.layers,right.past_key_values.layers,strict=True)
                  for x,y in ((a.keys,b.keys),(a.values,b.values)))
        generated=m.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=8,do_sample=False)
        if not good or not cache or p!=plan["parameters"] or right.logits.shape[-1]!=151936 or generated.shape!=(1,72):
            raise ValueError("Native model failed physical BF16 equality or generation")
        witness[role]={"parameters":p,"full_logits_bitwise":good,"all_KV_bitwise":cache,"shape":list(right.logits.shape),
                        "greedy8_ids":generated[0,-8:].tolist()}
    save(REPORT/"generation_probe.json",witness)
    score(plan,inputs,anchor,ready)


@torch.inference_mode()
def score(plan,inputs,anchor=None,models=None):
    if anchor is None:
        anchor=load_qwen_rank128_compact_value(plan["start"]["path"],DEVICE,SOURCE.STATE)
    if models is None:
        models={arm:native(DEVICE,arm) for arm in (ARM,CONTROL)}
    models={"qualified_3p1762":anchor,**models}
    ref=OLD.EXCHANGE.QUALIFIED.native(DEVICE)
    panels={"new_blind":VALUES.sequence_inputs(plan["data"]["blind"]),
            "original_probe":{(d,j+1):x for d,v in inputs.items() for j,x in enumerate(v["probe"])}}
    all_scores={}
    for panel,seq in panels.items():
        reference=READOUT.run_reference(ref,seq,DEVICE)
        raw={tag:READOUT.measure(m,tag,DEVICE,seq,reference) for tag,m in models.items()}
        del reference
        stats=VALUES.by_domain(seq,raw)
        gate={tag:VALUES.verdict({d:{"constrained":x[tag]} for d,x in stats.items()}) for tag in models}
        path=REPORT/f"{panel}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(path,[x for group in raw.values() for x in group])
        all_scores[panel]={"native_probe_each_domain":stats,"gates":gate,"raw_sha256":sha256(path)}
        print("Original gates on physical aliases",panel,gate,flush=True)
    qualified=all(s["gates"][ARM]["passed"] for s in all_scores.values())
    save(REPORT/"static_rank_transfer.json",{"native_probes":all_scores,"admitted_for_natural_qualification":qualified,
          "admitted_for_export":qualified,"actual_physical_parameters":plan["parameters"]})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run","score","fresh","utility"))
    args=parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    with (REPORT/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,inputs=freeze()
        if args.action=="run":
            run(plan,inputs)
        elif args.action=="score":
            score(plan,inputs)
        elif args.action!="freeze":
            if not read(REPORT/"static_rank_transfer.json")["admitted_for_natural_qualification"]:
                raise ValueError("The fixed original quality gate rejected this candidate")
            with patch.multiple(SOURCE,REPORT=REPORT,WORK=WORK,ARM=ARM,native=native,DEVICE=DEVICE,
                                OUT=REPORT/"fresh_capacity_screen",STRICT=REPORT/"strict_prior_natural"):
                SOURCE.continue_gate(args.action)


if __name__=="__main__":
    main()
