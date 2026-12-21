"""Share Q/K RMS compensation directions in a smaller native BF16 checkpoint."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
import safetensors.torch as st

import olmo7b_alias_reallocate as shared
import olmo7b_exact_packed_gains as physical_parent

old = shared.old
read, save, digest = shared.read, shared.save, shared.digest
REPORT = shared.REPORT.with_name("shared_qk_rms_basis")
WORK = shared.WORK.with_name(REPORT.name)
OUT = WORK/"rank384_shared_qk_rms12"
MAP = "shared_qk_rms.json"
RANK, WIDTH = 12, 4096
DOSES = (4,8,12)
SIDES = ("q","k")


def freeze():
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    file=REPORT/"protocol.json"
    if file.exists():
        frozen=read(file)
        if any(digest(Path(p))!=h for p,h in frozen["pins"].items()):
            raise ValueError("Frozen shared basis inputs changed")
        return frozen
    with patch.multiple(shared,REPORT=WORK/"corpus_input",WORK=WORK/"corpus_work"):
        corpus=shared.freeze()
    groups=[[r for r in corpus["fit"] if r["domain"]==d] for d in old.DOMAINS]
    train=groups[0][:4]+groups[1][:6]
    fit=groups[0][4:]+groups[1][6:]
    for key in ("id","source_sha256","host"):
        tr,fi,ck=({r[key] for r in panel if key in r} for panel in (train,fit,corpus["check"]))
        if tr&fi or tr&ck or fi&ck:
            raise ValueError(f"Calibration, native FIT and independent sources overlap: {key}")
    parent_audit=read(physical_parent.REPORT/"physical_audit.json")
    files=(Path(__file__),Path(shared.__file__),WORK/"corpus_input/protocol.json",
           physical_parent.REPORT/"physical_audit.json",physical_parent.REPORT/"native_exact_witness.json")
    payload={"pins":{str(f):digest(f) for f in files},"calibration":train,"fit":fit,
             "check":corpus["check"],"parent":str(physical_parent.OUT),
             "parent_sha256":parent_audit["model_sha256"],"parameters":parent_audit["physical_parameters"],
             "rank":RANK,"doses":list(DOSES),"fit_bounds":list(old.FIT_GATES),
             "check_bounds":list(old.CHECK_GATES),
             "design":"Fit one twelve-row joint basis to the two existing eight-row sketches at each depth. "
                      "Use the left eigenvectors of equal-domain, equal-page original BF16 sketch covariance "
                      "with Q/K side-energy normalization. Keep each side's distinct eight-by-twelve BF16 "
                      "mixing matrix. Preserve each active Q/K weight row and re-estimate the existing "
                      "diagonal residual for the loss from joint sharing. The same-shape native activation "
                      "replays rank depths by weakest-page denominator tail, then change 4, 8, or 12 depth "
                      "prefixes on a source-disjoint native FIT split. The original six native NLL and KL gates "
                      "apply; removing the single most favorable C4 page must also satisfy the mean NLL bound. "
                      "Compression-only arm has no minimum improvement hurdle. A physically written arm may "
                      "enter previously sealed independent gates only when fresh native FIT is admissible."}
    save(file,payload)
    return payload


class SharedBasis(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight=torch.nn.Parameter(weight,requires_grad=False)

    def forward(self, x):
        return F.linear(x,self.weight)


class SharedProjection(torch.nn.Module):
    def __init__(self, previous, active, diagonal, mix, basis):
        super().__init__()
        self.active=torch.nn.Parameter(active,requires_grad=False)
        self.diagonal=torch.nn.Parameter(diagonal,requires_grad=False)
        self.mix=torch.nn.Parameter(mix,requires_grad=False)
        self.basis=basis
        self.register_buffer("keep",previous.keep,persistent=False)
        self.out_features=previous.out_features
        self.energy_slot=previous.energy_slot

    def forward(self, x):
        values=F.linear(x,self.active)
        sketch=F.linear(self.basis(x),self.mix)
        energy=sketch.float().square().sum(-1)+x.float().square()@self.diagonal.float().square()
        result=values.new_zeros((*values.shape[:-1],self.out_features))
        result.index_copy_(-1,self.keep,values)
        result[...,self.energy_slot]=energy.sqrt().to(values.dtype)
        return result


def make_layer(attn, basis, details):
    common=SharedBasis(basis)
    return {side+"_proj":SharedProjection(getattr(attn,side+"_proj"),getattr(attn,side+"_proj").weight[:-9].detach().clone(),
                                         diagonal,mix,common) for side,(diagonal,mix) in details.items()}


@contextmanager
def install(model, bank, depths):
    with ExitStack() as stack:
        for i in depths:
            basis,detail=bank[i]
            attn=model.model.layers[i].self_attn
            stack.enter_context(patch.multiple(attn,**make_layer(attn,basis,detail)))
        yield


@torch.inference_mode()
def capture(model, windows):
    hidden={i:[] for i in range(32)}
    def hook(_, __, kwargs, i):
        hidden[i].append(kwargs["hidden_states"].cpu())
    with ExitStack() as scope,old.olmo_layer_rope(model):
        for i,layer in enumerate(model.model.layers):
            h=layer.self_attn.register_forward_pre_hook(lambda m,a,k,i=i:hook(m,a,k,i),with_kwargs=True)
            scope.callback(h.remove)
        for row in windows:
            ids=torch.tensor([row["ids"][:512]],device=model.device)
            model.model(input_ids=ids,use_cache=False)
    return hidden


def variance(x):
    return x.float().square().mean(-1)


def fit_layer(model, i, samples, domain_weights):
    layer=model.model.layers[i].self_attn
    mods=[getattr(layer,side+"_proj") for side in SIDES]
    linear=[p.weight[-9:-1] for p in mods]
    x=[h.to(model.device) for h in samples]
    ys=[torch.stack([F.linear(h,w) for w in linear],dim=-2).float() for h in x]
    norm=sum(y.square().mean(dim=(0,1,3))*p for y,p in zip(ys,domain_weights,strict=True)).sqrt().clamp_min(1e-8)
    scaled=torch.cat([w.float()/n for w,n in zip(linear,norm,strict=True)])
    y=[(v/norm[None,None,:,None]).reshape(-1,16) for v in ys]
    c=sum((v.mT@v)*(p/v.shape[0]) for v,p in zip(y,domain_weights,strict=True))
    _,space=torch.linalg.eigh(c)
    basis=(space[:,-RANK:].mT@scaled).bfloat16()
    mixes=[(m*n).bfloat16() for m,n in zip(space[:,-RANK:].split(8),norm,strict=True)]
    b_out=[F.linear(h,basis) for h in x]
    result={}
    for side,projection,mix,linear_old in zip(SIDES,mods,mixes,linear,strict=True):
        orig_diag=projection.weight[-1].float().square()
        decoded=mix.float()@basis.float()
        marginal=orig_diag+linear_old.float().square().sum(0)-decoded.square().sum(0)
        d=marginal.clamp_min(0).sqrt()
        level=[]
        for h,b in zip(x,b_out,strict=True):
            square=h.float().square()
            old_energy=F.linear(h,linear_old).float().square().sum(-1)+square@orig_diag
            new_sketch=F.linear(b,mix).float().square().sum(-1)
            new_diag=square@d.square()
            level.append(((old_energy-new_sketch).mean()/new_diag.mean().clamp_min(1e-12)).clamp(.95,1.05))
        correction=torch.stack(level).median()
        result[side]=((d*correction.sqrt()).bfloat16(),mix)
    before_loss=float(c.trace().clamp_min(1e-12))
    residual=float(torch.linalg.eigvalsh(c)[:-RANK].clamp_min(0).sum()/before_loss)
    return (basis,result),residual


def local_risk(model, i, recipe, samples):
    layer=model.model.layers[i].self_attn
    basis, detail=recipe
    trial=make_layer(layer,basis,detail)
    risks,changed={},{}
    for side in SIDES:
        old_p=getattr(layer,side+"_proj")
        candidate=trial[side+"_proj"]
        tails=[]
        diffs,coordinates=0,0
        for h in samples:
            h=h.to(model.device)
            a,b=old_p(h),candidate(h)
            active_a=a.index_select(-1,old_p.keep).view(torch.int16)
            active_b=b.index_select(-1,old_p.keep).view(torch.int16)
            diffs+=int((active_a!=active_b).sum())
            coordinates+=active_a.numel()
            previous=variance(a)
            target=variance(b)
            tails.append(float(torch.quantile(((target-previous).abs()/previous.clamp_min(1e-8)).flatten(),.95)))
        risks[side]=tails
        changed[side]={"changed_active_bf16":diffs,"active_bf16":coordinates}
    return {"worst_page_qk_variance_p95":max(max(v) for v in risks.values()),
            "balanced_mean_qk_p95":float(np.mean([z for v in risks.values() for z in v])),
            "active_rounding":changed,"page_risk":risks}


def quality(rows,plan):
    out=old.summaries({"shared":rows},plan["fit_bounds"])["shared"]
    c4=sorted(v["nll_delta_nats"] for v in rows.values() if v["domain"]=="c4_train")
    trim=float(np.mean(c4[1:]))
    limit=max(v[k]/cap for v in out["domains"].values() for k,cap in
              zip(("mean_nll","worst_document_nll","mean_kl"),plan["fit_bounds"],strict=True))
    return out|{"c4_mean_without_best_page":trim,"risk":max(limit,trim/plan["fit_bounds"][0]),
                "admissible":out["passed"] and trim<=plan["fit_bounds"][0]}


@torch.inference_mode()
def fit(plan,device):
    parent=Path(plan["parent"])
    if digest(parent/"model.safetensors")!=plan["parent_sha256"]:
        raise ValueError("Precise physical parent changed")
    model=shared.load_packed(parent,device)
    captured=capture(model,plan["calibration"])
    total={k:sum(r["domain"]==k for r in plan["calibration"]) for k in old.DOMAINS}
    weights=[.5/total[r["domain"]] for r in plan["calibration"]]
    bank,local={},{}
    for i in range(32):
        bank[i],residual=fit_layer(model,i,captured[i],weights)
        local[i]=local_risk(model,i,bank[i],captured.pop(i))|{"joint_sample_covariance_residual":residual}
    ranks=sorted(local,key=lambda i:(local[i]["worst_page_qk_variance_p95"],
                                     local[i]["balanced_mean_qk_p95"],i))
    results={}
    with old.olmo_layer_rope(model):
        base,_=old.baseline(model,plan["fit"],False)
        for count in DOSES:
            ids=ranks[:count]
            with install(model,bank,ids):
                rows=old.measure(model,plan["fit"],base,{},{},{})
            metric=quality(rows,plan)
            results[count]=metric
            print("Shared basis native FIT",count,ids,metric["admissible"],metric["risk"],metric["domains"],flush=True)
    valid=[k for k,v in results.items() if v["admissible"]]
    winner=max(valid) if valid else min(results,key=lambda k:(results[k]["risk"],k))
    evidence={"protocol_sha256":digest(REPORT/"protocol.json"),"local_ranking":ranks,"local":local,
              "native":results,"winner":winner,"written_depths":ranks[:winner],"admitted":bool(valid)}
    save(REPORT/"fit_selection.json",evidence)
    return evidence,{i:(bank[i][0].cpu(),{side:(d.cpu(),m.cpu()) for side,(d,m) in bank[i][1].items()})
                     for i in ranks[:winner]}


def export(plan,bank):
    path=Path(plan["parent"])
    draft=OUT.with_name(OUT.name+".partial")
    draft.mkdir()
    base=st.load_file(path/"model.safetensors")
    state=dict(base)
    for i,(basis,detail) in bank.items():
        state[f"shared_qk_rms.{i}.basis"]=basis
        for side,(diagonal,mix) in detail.items():
            key=f"model.layers.{i}.self_attn.{side}_proj.weight"
            state[key]=torch.cat((base[key][:-9],diagonal[None]))
            state[f"shared_qk_rms.{i}.{side}_mix"]=mix
    save(draft/MAP,{"depths":sorted(bank),"rank":RANK})
    st.save_file(state,draft/"model.safetensors",metadata={"format":"pt"})
    for f in path.iterdir():
        if f.is_file() and f.name!="model.safetensors":
            (draft/f.name).hardlink_to(f)
    with safe_open(draft/"model.safetensors",framework="pt") as f:
        for key,value in state.items():
            if not torch.equal(f.get_tensor(key).view(torch.int16),value.view(torch.int16)):
                raise ValueError(f"Shared basis physical readback mismatch: {key}")
    draft.rename(OUT)
    difference=sum(v.numel() for v in base.values())-sum(v.numel() for v in state.values())
    if difference!=len(bank)*((16-RANK)*WIDTH-16*RANK):
        raise ValueError("Shared BF16 directions did not achieve the prescribed physical reduction")
    audit={"checkpoint":str(OUT),"physical_parameters":plan["parameters"]-difference,
           "parent_parameters":plan["parameters"],"removed_bf16":difference,
           "depths":sorted(bank),"rank":RANK,"model_sha256":digest(OUT/"model.safetensors"),
           "package_bytes_saved":sum(f.stat().st_size for f in path.iterdir() if f.is_file())-
                                 sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())}
    save(REPORT/"physical_audit.json",audit)
    return audit


def load_shared(path,device):
    path=Path(path)
    recipe=read(path/MAP)
    load=st.load_file
    bank={}
    def unpack(file,*args,**kwargs):
        state=load(file,*args,**kwargs)
        if Path(file)!=path/"model.safetensors":
            return state
        for i in recipe["depths"]:
            basis=state.pop(f"shared_qk_rms.{i}.basis")
            if basis.shape!=(recipe["rank"],WIDTH) or basis.dtype!=torch.bfloat16:
                raise ValueError("Invalid shared Q/K basis")
            detail={}
            for side in SIDES:
                key=f"model.layers.{i}.self_attn.{side}_proj.weight"
                matrix=state[key]
                mix=state.pop(f"shared_qk_rms.{i}.{side}_mix")
                if mix.shape!=(8,recipe["rank"]) or mix.dtype!=torch.bfloat16:
                    raise ValueError("Invalid Q/K mixing shape")
                detail[side]=(matrix[-1],mix)
                state[key]=torch.cat((matrix[:-1],matrix.new_zeros((8,WIDTH)),matrix[-1:]))
            bank[i]=(basis,detail)
        return state
    with patch.object(st,"load_file",unpack):
        model=shared.load_packed(path,device)
    for i,(basis,detail) in bank.items():
        layer=model.model.layers[i].self_attn
        entries={s:(d.to(device),m.to(device)) for s,(d,m) in detail.items()}
        for name,p in make_layer(layer,basis.to(device),entries).items():
            setattr(layer,name,p)
    return model


@torch.inference_mode()
def qualify(plan, evidence, bank, audit, device):
    parent=shared.load_packed(plan["parent"],device)
    candidate=load_shared(OUT,device)
    actual=sum(p.numel() for p in candidate.parameters())
    if actual!=audit["physical_parameters"]:
        raise ValueError(f"Cold shared model parameter count differs: {actual}")
    reference={i:(basis.to(device),{side:(d.to(device),m.to(device)) for side,(d,m) in detail.items()})
               for i,(basis,detail) in bank.items()}
    ids=torch.tensor([plan["fit"][0]["ids"][:129]],device=device)
    with old.olmo_layer_rope(parent),old.olmo_layer_rope(candidate):
        with install(parent,reference,evidence["written_depths"]):
            expected=parent(input_ids=ids,use_cache=False).logits
        real=candidate(input_ids=ids,use_cache=False).logits
        if not torch.equal(expected.view(torch.int16),real.view(torch.int16)):
            raise ValueError("Cold checkpoint is not the native BF16 FIT entity")
        save(REPORT/"cold_pack_witness.json",{"equal_bf16_logits":real.numel(),"parameters":actual,
                                            "model_sha256":audit["model_sha256"]})
        if not evidence["admitted"]:
            return False
        base,_=old.baseline(parent,plan["check"],False)
        docs=old.measure(candidate,plan["check"],base,{},{},{})
    outcome=old.summaries({"cold":docs},plan["check_bounds"])["cold"]
    save(REPORT/"archive_check.json",outcome|{"model_sha256":audit["model_sha256"]})
    print("Cold independent shared basis",outcome["passed"],outcome["domains"],flush=True)
    return outcome["passed"]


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
        evidence,bank=fit(plan,device)
        gc.collect()
        torch.cuda.empty_cache()
        audit=export(plan,bank)
        passed=qualify(plan,evidence,bank,audit,device)
        save(REPORT/"outcome.json",{"native_fit_pass":evidence["admitted"],"archive_pass":passed,
                                    "independent_opened":evidence["admitted"],"original_opened":False,
                                    "eligible_for_original":passed,"physical_parameters":audit["physical_parameters"]})


if __name__=="__main__":
    main()
