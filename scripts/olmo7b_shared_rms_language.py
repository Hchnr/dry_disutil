"""Fit rank-12 shared Q/K RMS mixers to true-token and native-competitor sensitivities."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import olmo7b_language_rms_corpus as corpus
import olmo7b_shared_rms_joint_errors as joint

base=joint.base
old=base.old
read,save,digest=base.read,base.save,base.digest
REPORT=corpus.REPORT
WORK=base.WORK.with_name(REPORT.name)
OUT=WORK/"rank384_qk_rms12_language"
GEOMETRY=base.REPORT/"source_weight_geometry.json"
DEPTHS,DOSES=12,(4,8,12)
RIDGE,LANGUAGE,STEP_LIMIT=.035,.8,.20
SIDES=("q","k")


def freeze():
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    file=REPORT/"protocol.json"
    if file.exists():
        r=read(file)
        if any(digest(Path(p))!=h for p,h in r["pins"].items()):
            raise ValueError("Language calibration source changed")
        return r
    source=corpus.select()
    physical=read(base.physical_parent.REPORT/"physical_audit.json")
    geometry=read(GEOMETRY)
    if geometry["parent_sha256"]!=physical["model_sha256"]:
        raise ValueError("Weight-only depth ranking points to a different parent")
    depths=sorted(geometry["depths"],key=lambda x:(x["joint_rank12_discarded_linear_energy"],x["depth"]))[:DEPTHS]
    files=(Path(__file__),Path(corpus.__file__),Path(joint.__file__),Path(base.__file__),corpus.OUTPUT,GEOMETRY,
           base.physical_parent.REPORT/"physical_audit.json",base.physical_parent.REPORT/"native_exact_witness.json")
    p={k:source[k] for k in ("calibration","fit","check")}
    p|={"pins":{str(f):digest(f) for f in files},"source_list_sha256":source["official_pg19_train_list_sha256"],
        "parent":physical["checkpoint"],"parent_sha256":physical["model_sha256"],
        "parameters":physical["physical_parameters"],"rank":base.RANK,"doses":list(DOSES),
        "weight_only_depths":[x["depth"] for x in depths],"fit_bounds":list(old.FIT_GATES),
        "check_bounds":list(old.CHECK_GATES),"ridge":RIDGE,"language_fraction":LANGUAGE,"step_limit":STEP_LIMIT,
        "design":"On eight disjoint new calibration pages freeze all original parameters. Differentiable zero "
                 "log-denominator probes at Q/K after native RMSNorm produce one VJP for mean suffix NLL and "
                 "three VJPs for the parent-selected hardest non-target competitor minus true logit, at fixed "
                 "uniform suffix positions. Use the derivative to predict task drift from shared RMS errors. "
                 "Fit each layer's two compact mixing matrices and diagonal scales by balanced ridge with "
                 "native per-position variance regularization. Keep the same shared rank twelve. Fix the initial "
                 "twelve eligible depths by parent weight-only geometry. Rank these on calibration by first-order "
                 "language drift and run native frozen four/eight/twelve-layer prefixes plus an unadjusted "
                 "matched eight-layer control on entirely new FIT. Open the new independent set only if a "
                 "physical candidate passes unchanged FIT noninferiority limits. Official gates follow."}
    save(file,p)
    return p


def capture_gradients(model,plan):
    depths=plan["weight_only_depths"]
    records={i:[] for i in depths}
    model.requires_grad_(False)
    gates,hidden={},{}
    enabled=True
    def collect(_, __, kw, i):
        hidden[i]=kw["hidden_states"].detach().cpu()
    def response(_, __, out, key):
        if enabled:
            return (out.float()*torch.exp(-.5*gates[key])[None,:,None]).to(out.dtype)
        return out
    with old.olmo_layer_rope(model), ExitStack() as scope:
        for i in depths:
            layer=model.model.layers[i].self_attn
            h=layer.register_forward_pre_hook(lambda m,a,k,i=i: collect(m,a,k,i),with_kwargs=True)
            scope.callback(h.remove)
            for side in SIDES:
                hook=getattr(layer,side+"_norm").register_forward_hook(lambda m,a,y,key=(i,side):response(m,a,y,key))
                scope.callback(hook.remove)
        for ri,row in enumerate(plan["calibration"]):
            tokens=torch.tensor(row["ids"],device=model.device)
            size=len(tokens)-1
            suffix=size//2
            gates={(i,side):torch.zeros(size,device=model.device,requires_grad=True) for i in depths for side in SIDES}
            raw=model(input_ids=tokens[:-1][None],use_cache=False).logits[0,suffix:]
            target=tokens[suffix+1:]
            if ri==0:
                enabled=False
                try:
                    with torch.no_grad():
                        reference = model(input_ids=tokens[:-1][None],use_cache=False).logits[0,suffix:]
                    if not torch.equal(raw.detach().view(torch.int16),reference.view(torch.int16)):
                        raise ValueError("The zero log-RMS language probes changed native parent logits")
                finally:
                    enabled=True
            logits=raw.float()
            nll=F.cross_entropy(logits,target)
            probe_positions=torch.linspace(0,len(target)-1,3,device=model.device).long()
            rows=logits[probe_positions]
            labels=target[probe_positions,None]
            top=rows.detach().topk(2).indices
            competitors=torch.where(top[:,:1]==labels,top[:,1:],top[:,:1])
            margin=(rows.gather(-1,competitors)-rows.gather(-1,labels)).flatten()
            objectives=(nll,*margin.unbind())
            grads=[]
            for j,q in enumerate(objectives):
                diff=torch.autograd.grad(q,tuple(gates.values()),retain_graph=j<len(objectives)-1)
                if any(not torch.isfinite(z).all() for z in diff):
                    raise ValueError(f"Nonfinite log-RMS language response on calibration page {ri}")
                grads.append([x.detach().cpu() for x in diff])
            for offset,i in enumerate(depths):
                vector=torch.stack([torch.stack(g[2*offset:2*offset+2]) for g in grads])
                records[i].append((hidden[i],vector))
            print("Native language VJPs",ri+1,"/",len(plan["calibration"]),flush=True)
    return records


def local_pages(model,depth,basis,captured):
    layer=model.model.layers[depth].self_attn
    projections=[getattr(layer,s+"_proj") for s in SIDES]
    for raw,gradient in captured:
        h=raw.to(model.device)
        before=[p(h)[0].float().square().sum(-1) for p in projections]
        active=[F.linear(h,p.weight[:-9])[0].float().square().sum(-1) for p in projections]
        yield {"z":F.linear(h,basis)[0],"hidden_squared":h[0].float().square(),
               "target":before,"active":active},gradient.to(model.device)


def drift(pages,detail):
    changes=[]
    for page,grad in pages:
        _,err=joint.rhs_features(page,detail)
        target=(grad*torch.stack(err)[None]).sum(dim=(1,2))
        changes.append(target.tolist())
    array=np.array(changes)
    return {"mean_abs_nll":float(np.abs(array[:,0]).mean()),"worst_abs_nll":float(np.abs(array[:,0]).max()),
            "mean_abs_competitor_margin":float(np.abs(array[:,1:]).mean()),
            "worst_abs_competitor_margin":float(np.abs(array[:,1:]).max()),
            "per_page_first_order":changes}


def fit_language(pages,rough,weights):
    side_x,side_y,lang_x,lang_y=[],[],[],[]
    for (page,grad),w in zip(pages,weights,strict=True):
        features,error=joint.rhs_features(page,rough)
        target=torch.stack(error)
        dx=torch.cat([g@f for g,f in zip(grad.unbind(1),features,strict=True)],dim=-1)
        residual=(grad*target[None]).sum((1,2))
        # Split each page's budget equally between mean target NLL and three hard-token margins.
        proportions=dx.new_tensor((.5,1/6,1/6,1/6)).sqrt()
        lang_x.append(dx*proportions[:,None]*(w**.5))
        lang_y.append(residual*proportions*(w**.5))
        raw=torch.block_diag(*features)
        scale=(w/raw.shape[0])**.5
        side_x.append(raw*scale)
        side_y.append(target.flatten()*scale)
    lx,ly,sx,sy=(torch.cat(x).double() for x in (lang_x,lang_y,side_x,side_y))
    a=(LANGUAGE/lx.square().sum().clamp_min(1e-18)).sqrt()
    b=((1-LANGUAGE)/sx.square().sum().clamp_min(1e-18)).sqrt()
    design=torch.cat((a*lx,b*sx))
    responses=torch.cat((a*ly,b*sy))
    gram=design.mT@design
    regularize=RIDGE*gram.diag().mean()
    prediction=torch.linalg.solve(gram+regularize*torch.eye(gram.shape[0],device=gram.device,dtype=gram.dtype),
                                  -design.mT@responses)
    result={}
    for side,step in zip(SIDES,prediction.chunk(2),strict=True):
        diagonal,base_mix=rough[side]
        adjustment=step[:-1].reshape_as(base_mix).float()
        magnitude=STEP_LIMIT*base_mix.float().norm()/adjustment.norm().clamp_min(1e-18)
        candidate=(base_mix.float()+.75*adjustment*magnitude.clamp_max(1.)).bfloat16().contiguous()
        compensation=(diagonal.float()*(1+.75*step[-1].float().clamp(-.05,.05)).sqrt()).bfloat16().contiguous()
        result[side]=(compensation,candidate)
    return result


def fit(plan,device):
    folder=Path(plan["parent"])
    if digest(folder/"model.safetensors")!=plan["parent_sha256"]:
        raise ValueError("The previously qualified packed parent changed")
    model=base.shared.load_packed(folder,device)
    gradients=capture_gradients(model,plan)
    counts={d:sum(r["domain"]==d for r in plan["calibration"]) for d in old.DOMAINS}
    weights=[.5/counts[r["domain"]] for r in plan["calibration"]]
    initial,updated,metrics={},{},{}
    with torch.inference_mode():
        for i in plan["weight_only_depths"]:
            capture=gradients.pop(i)
            (basis,rough),residual=base.fit_layer(model,i,[x[0] for x in capture],weights)
            rough={s:(d.contiguous(),m.contiguous()) for s,(d,m) in rough.items()}
            pages=list(local_pages(model,i,basis,capture))
            detail=fit_language(pages,rough,weights)
            initial[i]=(basis,rough)
            updated[i]=(basis,detail)
            metrics[i]={"initial":drift(pages,rough),"language":drift(pages,detail),
                        "rank12_sample_spectral_residual":residual}
        ranking=sorted(metrics,key=lambda i:(metrics[i]["language"]["worst_abs_nll"],
                          metrics[i]["language"]["worst_abs_competitor_margin"],i))
        results={}
        with old.olmo_layer_rope(model):
            gold,_=old.baseline(model,plan["fit"],False)
            for n in DOSES:
                with base.install(model,updated,ranking[:n]):
                    measured=old.measure(model,plan["fit"],gold,{},{},{})
                results[n]=base.quality(measured,plan)
                print("Language RMS native FIT",n,ranking[:n],results[n]["admissible"],results[n]["domains"],flush=True)
            with base.install(model,initial,ranking[:8]):
                control=base.quality(old.measure(model,plan["fit"],gold,{},{},{}),plan)
        passed=[n for n,m in results.items() if m["admissible"]]
        winner=max(passed) if passed else min(results,key=lambda k:(results[k]["risk"],k))
        written=ranking[:winner]
        evidence={"protocol_sha256":digest(REPORT/"protocol.json"),"language_probes_per_page":4,
                  "local":metrics,"local_ranking":ranking,"winner":winner,"written_depths":written,
                  "admitted":bool(passed),"native":results,"control_at_same_eight_depths":control}
        save(REPORT/"fit_selection.json",evidence)
        return evidence,{i:(updated[i][0].cpu().contiguous(),
                             {s:(d.cpu().contiguous(),m.cpu().contiguous()) for s,(d,m) in updated[i][1].items()})
                         for i in written}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","fit"))
    cli.add_argument("--device",type=int,choices=(5,6,3),default=5)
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
        outcome,bank=fit(plan,device)
        gc.collect()
        torch.cuda.empty_cache()
        with patch.multiple(base,REPORT=REPORT,WORK=WORK,OUT=OUT):
            audit=base.export(plan,bank)
            recognized=base.qualify(plan,outcome,bank,audit,device)
        save(REPORT/"outcome.json",{"native_fit_pass":outcome["admitted"],"independent_opened":outcome["admitted"],
                                    "archive_pass":recognized,"original_opened":False,"eligible_for_original":recognized,
                                    "physical_parameters":audit["physical_parameters"]})


if __name__=="__main__":
    main()
