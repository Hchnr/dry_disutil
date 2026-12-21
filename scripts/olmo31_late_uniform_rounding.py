"""Match the inherited BF16 dose when pure global scaling jumps across the target."""

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch

import torch
from query_layered_frontier import write_student
from safetensors import safe_open
from safetensors.torch import load_file

from drydistill.fusion_export import Weights
from drydistill.query_compact import read_weights
from scripts import olmo31_late_uniform_donor as trial
from scripts.ifeval_run import sha, verify, write_json

REPORT=trial.REPORT/"boundary_rounding"
RAW=trial.RAW/"boundary_rounding"
ART=trial.ART/"boundary_rounding"
LOCK=REPORT/"protocol.json"
PURE_LOCK=trial.LOCK
PURE_PIN=trial.pin
FAILURE=trial.phase.ART/"late_uniform_donor"/"build.log"
SEED=2026121919
ROLES=trial.UNIFORM
read=trial.read


def freeze():
    if LOCK.exists():
        p=read(LOCK)
        for path,checksum in p["sources"].items():
            verify(Path(path),checksum)
        return p
    pure=PURE_PIN()
    if "No one-scalar BF16 endpoint matched" not in FAILURE.read_text():
        raise ValueError("Expected pure-scalar dose failure before a rounded control")
    plan=pure | {"sources":pure["sources"]|{str(x):sha(x) for x in (PURE_LOCK,FAILURE,Path(__file__))},
                "scope":pure["scope"]+" Pure single-scalar nearest run failed at the BF16 transition. "
                "Redo with deterministic seeded selection only among changed coordinates of adjacent global-scalar BF16 endpoints. "
                "Keep the prescribed target, fixed late support, diagnostic cohort, and physical reciprocal gain values.",
                "rounding_seed":SEED,"endpoints_bisection_steps":21,
                "boundary_rule":"Round to the lower endpoint, then sort only the legitimately switching native coordinates with "
                                "one fixed seeded device permutation and take the closest cumulative squared weight dose. "
                                "Use no per-layer scaling, prediction, or fit criterion."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    print("frozen independent rounding fallback",sha(LOCK),flush=True)
    return plan


def receipt(role):
    return REPORT/f"{role}.json"


def dose(pairs,scalar):
    return [float(((base+scalar*delta).bfloat16().float()-base).square().sum(dtype=torch.float64)) for base,delta in pairs]


def agree_on_boundary(pairs,target,device):
    lo,hi=0.,.75
    if sum(dose(pairs,hi))<target:
        raise ValueError("Inherited dose outside the allowed scalar bracket")
    for _ in range(21):
        mid=(lo+hi)/2
        if sum(dose(pairs,mid))<target:
            lo=mid
        else:
            hi=mid
    a,z=dose(pairs,lo),dose(pairs,hi)
    energy_lo,energy_hi=sum(a),sum(z)
    if not energy_lo<=target<=energy_hi:
        raise ValueError("Actual BF16 energies did not bracket the inherited dose")
    pending,gains=[],[]
    for base,delta in pairs:
        low=(base+lo*delta).bfloat16()
        high=(base+hi*delta).bfloat16()
        ids=(low!=high).flatten().nonzero().flatten()
        origin=base.flatten()[ids].double()
        before=low.flatten()[ids].double()
        after=high.flatten()[ids]
        change=(after.double()-origin).square()-(before-origin).square()
        if bool((change<0).any()):
            raise ValueError("A higher positive scalar reduced realized energy")
        pending.append((low,ids,after))
        gains.append(change)
    jumps=torch.cat(gains)
    order=torch.randperm(jumps.numel(),device=device,generator=torch.Generator(device=device).manual_seed(SEED))
    cumulative=torch.cat((jumps.new_zeros(1),jumps[order].cumsum(0)))
    count=int((cumulative-(target-energy_lo)).abs().argmin())
    choose=torch.zeros(jumps.numel(),device=device,dtype=torch.bool)
    choose[order[:count]]=True
    outputs, totals, start=[],[],0
    for (low,ids,upper),(base,_) in zip(pending,pairs,strict=True):
        chosen=choose[start:start+len(ids)]
        low.flatten()[ids[chosen]]=upper[chosen]
        totals.append(float((low.float()-base).square().sum(dtype=torch.float64)))
        outputs.append(low.cpu())
        start+=len(ids)
    proof={"lower_scalar":lo,"upper_scalar":hi,"lower_energy":energy_lo,"upper_energy":energy_hi,
           "lower_layer_energies":a,"upper_layer_energies":z,"eligible_endpoint_switches":jumps.numel(),
           "taken_upper":count,"matched_layer_energies":totals,"actual":sum(totals),"target":target,
           "relative_error":abs(sum(totals)/target-1.),"random_seed":SEED}
    return outputs,proof


@torch.inference_mode()
def build(device):
    p=freeze()
    code,math=p["teacher_sources"]["code31"],p["teacher_sources"]["math31"]
    for model in (code,math):
        trial.audit_source(model)
    torch.cuda.set_device(device)
    stock=Path(code["path"])
    base=read_weights(stock)
    math_source=Weights(Path(math["path"]))
    columns=p["suppressed_columns_excluded"]
    trace=p["trace_donor"]
    verify(Path(trace["path"])/"model.safetensors",trace["weights_sha256"])
    bundle=p["reciprocal_gain_bundle"]
    verify(Path(bundle["path"]),bundle["sha256"])
    gain=load_file(bundle["path"])
    specs=[trial.sequence.MATRIX.format(i) for i in trial.LATE]
    pairs=[]
    with safe_open(Path(trace["path"])/"model.safetensors",framework="pt",device="cpu") as ref:
        if any(not torch.equal(base[k],ref.get_tensor(k)) for k in gain):
            raise ValueError("Raw Code and trace-only source gains must match before transport")
        trace_late_energy=[]
        for i,key in zip(trial.LATE,specs,strict=True):
            w=base[key].to(device=device,dtype=torch.float32)
            x=math_source.tensor(key,device).float()-w
            x[:,columns[i]]=0.
            d=ref.get_tensor(key).to(device=device,dtype=torch.float32)-w
            if bool(d[:,columns[i]].any()) or not bool(d.any()):
                raise ValueError("Trace-selected late FFN support changed")
            trace_late_energy.append(float(d.square().sum(dtype=torch.float64)))
            pairs.append((w,x))
    if abs(sum(trace_late_energy)-p["target_squared_dose"])>1e-5:
        raise ValueError("Actual archived trace-selected squared energy changed")
    outputs,physics=agree_on_boundary(pairs,p["target_squared_dose"],device)
    changed=sum(int(torch.count_nonzero(base[k]!=w)) for k,w in zip(specs,outputs,strict=True))
    if physics["relative_error"]>1e-6:
        raise ValueError("Deterministic native dose match was not within tolerance")
    base.update(zip(specs,outputs,strict=True))
    if len(base)!=355 or sum(w.numel() for w in base.values())!=p["parameters"] or any(w.dtype!=torch.bfloat16 for w in base.values()):
        raise ValueError("Native BF16 full-size parameter inventory changed")
    write_json(REPORT/"dose.json",{"protocol_sha256":sha(LOCK),"changed_coefficients":changed,
               "trace_late_energies":trace_late_energy,"new_fitting_positions":0,"model_forwards":0,"backward_steps":0,**physics})
    print("strict scalar bracket and exactly matched BF16 rounding",physics,flush=True)
    for role in ROLES:
        started=monotonic()
        if role=="uniform_reciprocal":
            base.update(gain)
        folder=ART/role
        digest=write_student(base,read(stock/"config.json"),stock,folder)
        copyfile(stock/"chat_template.jinja",folder/"chat_template.jinja")
        with safe_open(folder/"model.safetensors",framework="pt",device="cpu") as writer:
            if len(writer.keys())!=355 or any(not torch.equal(w,writer.get_tensor(k)) for k,w in base.items()):
                raise ValueError("Exported BF16 checkpoint differs from intended weights")
        write_json(receipt(role),{"protocol_sha256":sha(LOCK),"dose_sha256":sha(REPORT/"dose.json"),"path":str(folder),
                    "weights_sha256":digest,"parameters":p["parameters"],
                    "reciprocal_gains_sha256":bundle["sha256"] if role=="uniform_reciprocal" else None,
                    "tokenizer_sha256":sha(folder/"tokenizer.json"),"native_config_sha256":sha(folder/"config.json"),
                    "all_native_tensors_reloaded":355,"export_seconds":monotonic()-started})
        print("ready rounded late control",role,digest,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","build","run","report"))
    cli.add_argument("--device",default="cuda:4")
    cli.add_argument("--role",choices=ROLES)
    args=cli.parse_args()
    if args.stage=="build":
        build(args.device)
    elif args.stage=="freeze":
        freeze()
    else:
        with patch.multiple(trial,REPORT=REPORT,RAW=RAW,ART=ART,LOCK=LOCK,pin=freeze,receipt=receipt):
            if args.stage=="run":
                torch.cuda.set_device(args.device)
                trial.run(args.role,args.device)
            else:
                trial.report()
