"""Select native-bit-qualified compact Q/K layers for the frozen Math3.1 forward model."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import olmo31_math_forward_qk_transfer as prior
from scripts.ifeval_run import sha,verify,write_json
from drydistill.query_compact import CompactProjection,read_weights

READ,old=prior.READ,prior.old
REPORT=prior.REPORT.with_name("native_exact_qk_transfer")
WORK=prior.WORK.with_name(REPORT.name)
OUT=WORK/"math_forward_native_exact_qk"
ROLE="math_forward_native_exact_qk"
LOCK=REPORT/"protocol.json"
SHORTLIST={"norm001":.001,"norm003":.003}
MIN_CUT=1_000_000


def freeze():
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    if LOCK.exists():
        p=READ(LOCK)
        for file,value in p["pins"].items():
            verify(Path(file),value)
        return p
    first=prior.freeze()
    verdict=READ(prior.REPORT/"admission.json")
    if verdict["qualification_pass"] or (prior.REPORT/"independent_text.json").exists():
        raise ValueError("Exact-shape follow-up expects the original untouched independent set")
    unused=prior.REPORT/"qualification_corpus.json"
    guide=READ(unused)["calibration"]
    corpus=REPORT/"new_qualification_corpus.json"
    fresh=READ(corpus)["fit"]
    for key in ("id","source_sha256","host"):
        f,a,k,g=({r[key] for r in panel if key in r} for panel in (fresh,first["fit"],first["check"],guide))
        if f&(a|k|g) or g&(a|k):
            raise ValueError(f"New native exact guide/FIT overlaps prior sources by {key}")
    files=(Path(__file__),Path(prior.__file__),prior.LOCK,prior.REPORT/"admission.json",unused,corpus)
    payload=first|{"pins":{str(p):sha(p) for p in files}|first["pins"],"guide":guide,"fit":fresh,
                   "choices":SHORTLIST,"minimum_physical_cut":MIN_CUT,
                   "design":"The earlier twelve scored documents are excluded from every selection step. Compare "
                            "both aligned plane supports and zero vs one analytic compensation row on the eight "
                            "previously unused guide documents. Native Q/K screen uses the whole B1 prefill, "
                            "B1 final-token and assembled B8 final-token real hidden inputs. An exact tier requires "
                            "all active BF16 projection bits and FP32 RMS variance operands identical; the "
                            "normalized tier instead requires all active post-norm BF16 outputs identical. "
                            "In each layer choose the largest physical reduction satisfying its tier. Two "
                            "frozen candidates with at least one million fewer parameters may be scored on the "
                            "new FIT only; select the smaller checkpoint passing the unchanged language bound. "
                            "Previously sealed independent text and official panels remain held until admission."}
    write_json(LOCK,payload)
    return payload


@torch.inference_mode()
def activations(model,rows):
    out={i:[] for i in range(32)}
    with ExitStack() as scope,old.olmo_layer_rope(model):
        for i,layer in enumerate(model.model.layers):
            m=layer.self_attn
            handle=m.register_forward_pre_hook(lambda _m,_a,kw,i=i:out[i].append(kw["hidden_states"].cpu()),
                                               with_kwargs=True)
            scope.callback(handle.remove)
        for record in rows:
            ids=torch.tensor(record["ids"],device=model.device)[None]
            model.model(input_ids=ids,use_cache=False)
    return out


def norm(x,w,epsilon):
    k=x.float()
    lv=k.square().mean(-1,keepdim=True)
    return (w*(k*torch.rsqrt(lv+epsilon))).bfloat16(),lv+epsilon


def project(w,active,rank,device):
    layer=CompactProjection(w.shape[1],4096,active.tolist(),rank,device,w.dtype,bool(rank))
    layer.weight=torch.nn.Parameter(w,requires_grad=False)
    return layer


@torch.inference_mode()
def certify(layer,group,inputs,materials,rank):
    scores={}
    for side,(w,g,keep) in group.items():
        trial=project(w,keep,rank,w.device)
        before=materials[side]
        epsilon=getattr(layer,side+"_norm").variance_epsilon
        active_diff,normalized_diff,variance_diff,counts,positions=0,0,0,0,0
        for h,(a,ah,av) in zip(inputs,before,strict=True):
            b=trial(h)
            bh,bv=norm(b,g,epsilon)
            aa,bb=(y.index_select(-1,keep).view(torch.int16) for y in (a,b))
            na,nb=(y.index_select(-1,keep).view(torch.int16) for y in (ah,bh))
            active_diff+=int((aa!=bb).sum())
            normalized_diff+=int((na!=nb).sum())
            variance_diff+=int((av.view(torch.int32)!=bv.view(torch.int32)).sum())
            counts+=aa.numel()
            positions+=av.numel()
        scores[side]={"active_bf16_changed":active_diff,"normalized_active_bf16_changed":normalized_diff,
                      "variance_operand_fp32_changed":variance_diff,"active_values":counts,"variance_positions":positions}
    exact=all(u["active_bf16_changed"]==0 and u["variance_operand_fp32_changed"]==0 for u in scores.values())
    norm_exact=all(u["normalized_active_bf16_changed"]==0 for u in scores.values())
    return {"exact":exact,"normalized":norm_exact,"sides":scores}


def change_size(bank):
    return sum((g.numel()-w.shape[0])*w.shape[1] for sides in bank.values() for w,g,_,_ in sides.values())


@torch.inference_mode()
def select(plan, model):
    pools,info=prior.weights_and_plans(model,plan)
    samples=activations(model,plan["guide"])
    winners={"exact":{},"normalized":{}}
    diagnostic,layout={},{}
    for i in sorted({v for b in pools.values() for v in b}):
        m=model.model.layers[i].self_attn
        real=[h.to(model.device) for h in samples.pop(i)]
        tails=[h[:,-1:].contiguous() for h in real]
        contexts=real+tails+[torch.cat(tails).contiguous()]
        native={}
        for side in prior.SIDES:
            p,n=getattr(m,side+"_proj"),getattr(m,side+"_norm")
            raw=[p(x) for x in contexts]
            native[side]=[(x,*norm(x,n.weight,n.variance_epsilon)) for x in raw]
        arms={}
        for family,lengths in pools.items():
            if i not in lengths:
                continue
            for rank in (0,1):
                raw={s:(w if rank else w[:-1].clone(),g,k) for s,(w,g,k) in lengths[i].items()}
                result=certify(m,raw,contexts,native,rank)
                values={s:t+(rank,) for s,t in raw.items()}
                arms[(family,rank)]=(result,values)
        diagnostic[i]={f"{key[0]}_r{key[1]}":z for key,(z,_) in arms.items()}
        layout[i]={}
        for tier in winners:
            options=[(key,x) for key,(z,x) in arms.items() if z[tier]]
            if options:
                key,choice=max(options,key=lambda x:(change_size({i:x[1]}),-x[0][1],-SHORTLIST[x[0][0]]))
                winners[tier][i]=choice
                layout[i][tier]=f"{key[0]}_r{key[1]}"
    return winners,{"parent_norm_support":info,"per_layer":diagnostic,"chosen_by_layer":layout}


@contextmanager
def install(model,banks):
    with ExitStack() as scopes:
        for i,sides in banks.items():
            layer=model.model.layers[i].self_attn
            for side,(w,g,k,r) in sides.items():
                scopes.enter_context(patch.object(layer,side+"_proj",project(w,k,r,model.device)))
                scopes.enter_context(patch.object(getattr(layer,side+"_norm"),"weight",torch.nn.Parameter(g,requires_grad=False)))
        yield


@torch.inference_mode()
def qualify(plan,device):
    d=Path(plan["source"]["path"])
    for n,h in (plan["source"]["shards"]|plan["source_metadata"]).items():
        verify(d/n,h)
    model=prior.compression_nll.load_checkpoint(d,device)
    selected,check=select(plan,model)
    metrics={}
    with old.olmo_layer_rope(model):
        baseline,_=old.baseline(model,plan["fit"],False)
        for role,parent in selected.items():
            cut=change_size(parent)
            print("Native qualified layers",role,len(parent),cut,flush=True)
            if cut<plan["minimum_physical_cut"]:
                continue
            with install(model,parent):
                values=old.measure(model,plan["fit"],baseline,{},{},{})
            stats=old.summaries({role:values},plan["qualification_bounds"])[role]
            metrics[role]=stats|{"parameters_removed":cut,"layers":sorted(parent)}
            print("New native bit-guarded FIT",role,stats["passed"],stats["domains"],flush=True)
    eligible=[r for r,v in metrics.items() if v["passed"]]
    winner=max(eligible,key=lambda r:metrics[r]["parameters_removed"]) if eligible else min(
        metrics,key=lambda r:metrics[r]["parameters_removed"],default=None)
    evidence={"protocol_sha256":sha(LOCK),"models":metrics,"selected_role":winner,
              "admitted_for_independent":bool(eligible),"local_native_screen":check}
    write_json(REPORT/"qualification.json",evidence)
    if winner is None:
        return evidence,{}
    return evidence,{i:{s:(w.cpu().contiguous(),g.cpu().contiguous(),k.cpu().contiguous(),r)
                        for s,(w,g,k,r) in v.items()} for i,v in selected[winner].items()}


def export(plan,bank):
    src=Path(plan["source"]["path"])
    partial=OUT.with_name(OUT.name+".partial")
    partial.mkdir()
    original=read_weights(src)
    altered=dict(original)
    config=READ(src/"config.json")
    changed={}
    for s,role in zip(prior.SIDES,("compact_query","compact_key"),strict=True):
        spec=[None]*len(config["layer_types"])
        for i,sides in bank.items():
            w,g,k,r=sides[s]
            wk=f"model.layers.{i}.self_attn.{s}_proj.weight"
            nk=f"model.layers.{i}.self_attn.{s}_norm.weight"
            if not torch.equal(w[:len(k)].view(torch.int16),original[wk][k].view(torch.int16)):
                raise ValueError("The kept Math3.1 weights changed")
            altered[wk],altered[nk]=w,g
            spec[i]={"keep":k.tolist(),"rank":r,"diagonal":bool(r)}
            changed[wk]={"old_rows":original[wk].shape[0],"native_retained_rows":len(k),
                         "stored_rows":w.shape[0],"has_diagonal":bool(r)}
            changed[nk]={"norm_weight":True}
        config[role]=spec
    for n in plan["source_metadata"]:
        if n not in ("config.json","model.safetensors.index.json"):
            (partial/n).hardlink_to((src/n).resolve())
    write_json(partial/"config.json",config)
    save_file(altered,partial/"model.safetensors",metadata={"format":"pt"})
    with safe_open(partial/"model.safetensors",framework="pt",device="cpu") as f:
        for k in f.keys():
            v=f.get_tensor(k)
            wanted=altered[k] if k in changed else original[k]
            if not torch.equal(v.view(torch.int16),wanted.view(torch.int16)):
                raise ValueError(f"Readback changed Math3.1 tensor {k}")
    size=sum(v.numel() for v in altered.values())
    if size!=plan["source"]["parameters"]-change_size(bank):
        raise ValueError("Physical native-exact Q/K counts differ")
    info={"checkpoint":str(OUT),"physical_parameters":size,"parameters_removed":change_size(bank),
          "model_sha256":sha(partial/"model.safetensors"),"tokenizer_sha256":sha(partial/"tokenizer.json"),
          "tensor_changes":changed,"protocol_sha256":sha(LOCK),"whole_output_head_bit_exact":True,
          "unchanged_main_tensors":len(altered)-len(changed)}
    write_json(partial/"mapping.json",info)
    partial.rename(OUT)
    write_json(REPORT/"physical_audit.json",info)
    return info


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","build","math","code","report"))
    cli.add_argument("--device",type=int,choices=(4,5),default=4)
    args=cli.parse_args()
    plan=freeze()
    if args.stage=="freeze":
        print(sha(LOCK),flush=True)
    elif args.stage=="report":
        with patch.multiple(prior,REPORT=REPORT,WORK=WORK,OUT=OUT,LOCK=LOCK,ROLE=ROLE):
            prior.final(plan)
    else:
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        device=torch.device("cuda",args.device)
        torch.cuda.set_device(device)
        with (old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as file:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with patch.multiple(prior,REPORT=REPORT,WORK=WORK,OUT=OUT,LOCK=LOCK,ROLE=ROLE):
                if args.stage=="build":
                    r,b=qualify(plan,device)
                    gc.collect()
                    torch.cuda.empty_cache()
                    if not b:
                        write_json(REPORT/"admission.json",{"qualification_pass":False,"independent_pass":False,
                                                            "selected_role":None})
                    else:
                        a=export(plan,b)
                        okay=prior.independent(plan,r,a,device)
                        write_json(REPORT/"admission.json",{"model_sha256":a["model_sha256"],
                                   "qualification_pass":r["admitted_for_independent"],"independent_pass":okay,
                                   "selected_role":r["selected_role"],"physical_parameters":a["physical_parameters"]})
                else:
                    prior.suite(plan,args.stage,device)
