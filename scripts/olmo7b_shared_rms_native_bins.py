"""Compress shared Q/K RMS sketches by fitting the native BF16 rounding intervals."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import olmo7b_language_rms_corpus as source
import olmo7b_shared_rms_basis as base

old=base.old
read,save,digest=base.read,base.save,base.digest
REPORT=source.REPORT.with_name("shared_qk_rms_native_bins")
WORK=base.WORK.with_name(REPORT.name)
OUT=WORK/"rank384_shared_qk_rms14_bins"
CORPUS=REPORT/"corpus.json"
GEOMETRY=base.REPORT/"source_weight_geometry.json"
RANK,GROUPS,STEPS,POOL=14,16,24,24
DOSES=(8,16,24)
SIDES=("q","k")


def freeze():
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    file=REPORT/"protocol.json"
    if file.exists():
        plan=read(file)
        if any(digest(Path(p))!=h for p,h in plan["pins"].items()):
            raise ValueError("Frozen bin-corrected RMS input changed")
        return plan
    with patch.multiple(source,REPORT=REPORT,OUTPUT=CORPUS,SALT="olmo7b-quantized-rms-carrier-bins-v1",
                        GUIDE_LENGTHS=(65,97,129,129,65,97,129,257)):
        corpus=source.select()
    parent=read(base.physical_parent.REPORT/"physical_audit.json")
    geometry=read(GEOMETRY)
    if geometry["parent_sha256"]!=parent["model_sha256"]:
        raise ValueError("Weight-only shortlist refers to a different parent")
    chosen=sorted(geometry["depths"],key=lambda r:(r["joint_rank12_discarded_linear_energy"],r["depth"]))[:POOL]
    blocks=[[r for r in corpus["calibration"] if r["domain"]==d] for d in old.DOMAINS]
    train=blocks[0][:4]+blocks[1][:4]
    screen=blocks[0][4:]+blocks[1][4:]
    for key in ("id","source_sha256","host"):
        fields=[{r[key] for r in rows if key in r} for rows in (train,screen,corpus["fit"],corpus["check"])]
        if any(a&b for i,a in enumerate(fields) for b in fields[:i]):
            raise ValueError(f"Calibration, screen or full FIT and independent panels overlap by {key}")
    pins=(Path(__file__),Path(source.__file__),Path(base.__file__),CORPUS,GEOMETRY,
          base.physical_parent.REPORT/"physical_audit.json",base.physical_parent.REPORT/"native_exact_witness.json")
    plan={"pins":{str(p):digest(p) for p in pins},"corpus_sha256":digest(CORPUS),
          "parent":parent["checkpoint"],"parent_sha256":parent["model_sha256"],
          "parameters":parent["physical_parameters"],"calibration":train,"screen":screen,
          "fit":corpus["fit"],"check":corpus["check"],"rank":RANK,"doses":list(DOSES),
          "depths":[r["depth"] for r in chosen],"fit_bounds":list(old.FIT_GATES),"check_bounds":list(old.CHECK_GATES),
          "optimization_steps":STEPS,"diagonal_groups":GROUPS,
          "design":"At each shortlisted layer use a shared rank-fourteen projection and an eight-by-fourteen "
                   "BF16 mixer at each side. Fit the mixers and sixteen sorted diagonal-weight amplitude groups "
                   "against the native energy-slot intervals around the two BF16 neighbors of each observed "
                   "target bit pattern (square the midpoint endpoints). Use an interior guard, fixed regularized "
                   "fake-rounded iterations, deltas limited in advance and no model backward. Rank active-and-RMS "
                   "bit retention on a separate eight-page native screen, with worst-page p90 variance as a tie. "
                   "Evaluate 8/16/24 depth prefixes with actual paired native language scores; score a same-rank "
                   "continuous sixteen-layer control at the same selected depths. Frozen independent holdout "
                   "opens only after admissible FIT, original gates after independent passes."}
    save(file,plan)
    return plan


def native_bins(values):
    """Return squared energy ranges whose sqrt rounds to positive finite BF16 values."""
    if values.dtype!=torch.bfloat16 or not torch.isfinite(values).all() or (values<0).any():
        raise ValueError("RMS carriers must be nonnegative finite BF16")
    pattern=values.view(torch.int16).int().bitwise_and(0x7fff)
    center=values.float()
    before=(pattern-1).clamp_min(0).to(torch.int16).view(torch.bfloat16).float()
    after=(pattern+1).clamp_max(0x7f7f).to(torch.int16).view(torch.bfloat16).float()
    return ((before+center)*.5).square(),((after+center)*.5).square()


def fake_bf16(t):
    return t+(t.bfloat16().float()-t).detach()


@torch.no_grad()
def collect(model,windows,depths):
    data={i:[] for i in depths}
    with ExitStack() as scope,old.olmo_layer_rope(model):
        for i in depths:
            mod=model.model.layers[i].self_attn
            h=mod.register_forward_pre_hook(lambda _m,_a,kw,i=i:data[i].append(kw["hidden_states"].cpu()),with_kwargs=True)
            scope.callback(h.remove)
        for row in windows:
            ids=torch.tensor([row["ids"][:512]],device=model.device)
            model.model(input_ids=ids,use_cache=False)
    return data


@torch.no_grad()
def descriptors(qk, z, pages):
    caps={s:[] for s in SIDES}
    for h in pages:
        for s in SIDES:
            m=getattr(qk,s+"_proj")
            y=m(h)
            carrier=y[...,m.energy_slot]
            lo,hi=native_bins(carrier)
            width=hi-lo
            caps[s].append({"lo":lo+width*.05,"hi":hi-width*.05,
                            "norm":(width*.5+y.float().square().sum(-1)*.001).clamp_min(1e-10)})
    return [F.linear(h,z).float() for h in pages],caps


def solve(qk, basis, reference, pages):
    z,targets=descriptors(qk,basis,pages)
    features=[h.float().square() for h in pages]
    params={}
    for s,(diagonal,mix) in reference.items():
        size=diagonal.numel()
        order=diagonal.float().argsort(stable=True)
        group=torch.empty_like(order)
        group[order]=torch.arange(size,device=order.device)*GROUPS//size
        params[s]=(diagonal.float(),mix.float(),group,
                   torch.zeros_like(mix,dtype=torch.float32,requires_grad=True),
                   torch.zeros(GROUPS,device=mix.device,requires_grad=True))
    opt=torch.optim.Adam([p for _,_,_,mx,d in params.values() for p in (mx,d)],lr=.018)

    def adjusted(s):
        diagonal,mix,group,delta,scales=params[s]
        amount=mix.square().mean().sqrt().clamp_min(1e-8)
        m=fake_bf16(mix+amount*delta.clamp(-.22,.22))
        d=fake_bf16(diagonal*(scales[group].clamp(-.18,.18).exp()))
        return d,m

    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        dosed={s:adjusted(s) for s in SIDES}
        losses=[]
        for i,(y,h2) in enumerate(zip(z,features,strict=True)):
            for s in SIDES:
                diagonal,mix=dosed[s]
                e=fake_bf16(F.linear(y,mix)).square().sum(-1)+h2@diagonal.square()
                b=targets[s][i]
                distance=((b["lo"]-e).clamp_min(0)+(e-b["hi"]).clamp_min(0))/b["norm"]
                losses.append(F.smooth_l1_loss(distance,torch.zeros_like(distance),beta=.5))
        residual=torch.stack(losses)
        regularization=sum((delta.square().mean()+scale.square().mean())*.005 for _,_,_,delta,scale in params.values())
        loss=residual.mean()+.5*residual.topk(4).values.mean()+regularization
        loss.backward()
        opt.step()
    return {s:tuple(w.detach().bfloat16().contiguous() for w in adjusted(s)) for s in SIDES}


@torch.no_grad()
def screen(model,depth,recipe,pages):
    attn=model.model.layers[depth].self_attn
    basis,detail=recipe
    changed=base.make_layer(attn,basis,detail)
    evidence=[]
    for h in pages:
        observed=[]
        for side in SIDES:
            old_p=getattr(attn,side+"_proj")
            new_p=changed[side+"_proj"]
            a,b=old_p(h),new_p(h)
            ra=a.index_select(-1,old_p.keep).view(torch.int16)
            rb=b.index_select(-1,old_p.keep).view(torch.int16)
            equal_active=(ra==rb).all(-1)
            old_variance,new_variance=base.variance(a),base.variance(b)
            observed.append({"active_exact":equal_active,
                             "carrier_exact":a[...,old_p.energy_slot].view(torch.int16)
                                                     ==b[...,new_p.energy_slot].view(torch.int16),
                             "joint_exact":equal_active&(old_variance.view(torch.int32)
                                                                ==new_variance.view(torch.int32)),
                             "variance_p90":float(torch.quantile(((old_variance-new_variance).abs()/
                                                                  old_variance.clamp_min(1e-12)).flatten(),.90))})
        evidence.append({k:float(torch.stack([v[k] for v in observed]).all(0).float().mean())
                         for k in ("active_exact","carrier_exact","joint_exact")} |
                        {"variance_p90":max(v["variance_p90"] for v in observed)})
    return {"worst_exact_token_fraction":min(x["joint_exact"] for x in evidence),
            "mean_exact_token_fraction":float(np.mean([x["joint_exact"] for x in evidence])),
            "worst_variance_p90":max(x["variance_p90"] for x in evidence),"pages":evidence}


def fit(plan,device):
    parent=Path(plan["parent"])
    if digest(parent/"model.safetensors")!=plan["parent_sha256"]:
        raise ValueError("Previously qualified packed parent changed")
    with torch.no_grad():
        model=base.shared.load_packed(parent,device)
        guides=collect(model,plan["calibration"],plan["depths"])
        probes=collect(model,plan["screen"],plan["depths"])
    counts={d:sum(r["domain"]==d for r in plan["calibration"]) for d in old.DOMAINS}
    weights=[.5/counts[r["domain"]] for r in plan["calibration"]]
    recovered,static,statistics={},{},{}
    for i in plan["depths"]:
        train=[h.to(device) for h in guides.pop(i)]
        test=[h.to(device) for h in probes.pop(i)]
        with torch.no_grad():
            (basis,start),residual=base.fit_layer(model,i,train,weights)
        basis=basis.contiguous()
        start={s:(d.contiguous(),m.contiguous()) for s,(d,m) in start.items()}
        candidate=solve(model.model.layers[i].self_attn,basis,start,train)
        static[i]=(basis,start)
        recovered[i]=(basis,candidate)
        statistics[i]={"native_bin_fit":screen(model,i,recovered[i],test),
                       "continuous_control":screen(model,i,static[i],test),
                       "joint_data_covariance_residual":residual}
        print("Native RMS bin screen",i,statistics[i]["native_bin_fit"]["worst_exact_token_fraction"],
              statistics[i]["native_bin_fit"]["mean_exact_token_fraction"],flush=True)
    ranked=sorted(statistics,key=lambda i:(-statistics[i]["native_bin_fit"]["worst_exact_token_fraction"],
                                         -statistics[i]["native_bin_fit"]["mean_exact_token_fraction"],
                                         statistics[i]["native_bin_fit"]["worst_variance_p90"],i))
    results={}
    with torch.inference_mode(),old.olmo_layer_rope(model):
        gold,_=old.baseline(model,plan["fit"],False)
        for n in DOSES:
            with base.install(model,recovered,ranked[:n]):
                data=old.measure(model,plan["fit"],gold,{},{},{})
            results[n]=base.quality(data,plan)
            print("Native bin-fitting language FIT",n,ranked[:n],results[n]["admissible"],results[n]["domains"],flush=True)
        with base.install(model,static,ranked[:16]):
            control=base.quality(old.measure(model,plan["fit"],gold,{},{},{}),plan)
    accepted=[n for n,x in results.items() if x["admissible"]]
    winner=max(accepted) if accepted else min(results,key=lambda n:(results[n]["risk"],n))
    written=ranked[:winner]
    evidence={"protocol_sha256":digest(REPORT/"protocol.json"),"local_ranking":ranked,"local":statistics,
              "winner":winner,"written_depths":written,"admitted":bool(accepted),"native":results,
              "continuous_control_at_same_sixteen_depths":control}
    save(REPORT/"fit_selection.json",evidence)
    return evidence,{i:(recovered[i][0].cpu().contiguous(),
                        {s:(d.cpu().contiguous(),m.cpu().contiguous()) for s,(d,m) in recovered[i][1].items()})
                     for i in written}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","fit"))
    cli.add_argument("--device",type=int,choices=(4,5),default=4)
    args=cli.parse_args()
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
        with patch.multiple(base,RANK=RANK,OUT=OUT,WORK=WORK,REPORT=REPORT):
            evidence,bank=fit(plan,device)
            gc.collect()
            torch.cuda.empty_cache()
            audit=base.export(plan,bank)
            passed=base.qualify(plan,evidence,bank,audit,device)
        save(REPORT/"outcome.json",{"native_fit_pass":evidence["admitted"],"independent_opened":evidence["admitted"],
                                    "archive_pass":passed,"original_opened":False,"eligible_for_original":passed,
                                    "physical_parameters":audit["physical_parameters"]})


if __name__=="__main__":
    main()
