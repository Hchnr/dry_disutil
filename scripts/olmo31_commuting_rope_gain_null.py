"""Run a matched BF16 RoPE commuting placebo from the frozen native donor."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from compression_nll import load_checkpoint
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_sliding_rotary_config
from scripts import olmo31_reciprocal_rope_gains as original
from scripts import report_olmo31_reciprocal_completions as completion
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

READ = original.read
ROOT = original.REPORT.with_name("olmo31_reciprocal_rope_commuting_null")
ART = original.ART.with_name(ROOT.name)
RAW = original.RAW.with_name(ROOT.name)
PLAN, RECEIPT, RESULT = ROOT / "protocol.json", ROOT / "construction.json", ROOT / "results.json"
KNOWN = {
    "protocol.json": "d08b18e72b07edc8659870db90330c0ca7b1c871a4a2322915f37a9d360285fe",
    "construction.json": "84ea3b61934bd34e7322b671f67a12a18bccee82d0fa57ea421cab4863ae7670",
    "results.json": "efbd74011888a4711aee52d630dfa73a597443cf64748010699a1065d39baeeb",
    "completion_audit.json": "40931891832886cc9560d7b802d205c76789f11760291dbfcad2503e4c60397d",
}
ROLES = (*original.ROLES,"commuting_null")
PROBE = original.DISTANCES


def freeze():
    for name,digest in KNOWN.items():
        verify(original.REPORT/name,digest)
    parent=READ(original.PLAN)
    built=READ(original.REPORT/"construction.json")
    source=READ(original.REPORT/"results.json")
    if source["protocol_sha256"]!=KNOWN["protocol.json"] or built["protocol_sha256"]!=KNOWN["protocol.json"]:
        raise ValueError("The reciprocal baseline must exactly match the locked construction and protocol")
    for r,h in source["raw_hashes"].items():
        verify(original.RAW/f"{r}.json",h)
    artifact=built["physically_changed_weights"]["reciprocal"]
    verify(Path(artifact["path"]),artifact["sha256"])
    f=[Path(__file__),Path(original.__file__),Path(completion.__file__),
       Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/olmo_decode.py"),
       Path(parent["parent"])/"config.json",Path(parent["settings"]["tokenizer"])]
    plan={
        **{key:parent[key] for key in ("cohort","settings","bootstrap","parent","parameters","parent_weights_sha256")},
        "source_sha256":{str(p):sha(p) for p in f},
        "reference_sha256":KNOWN,
        "reference_raw_sha256":source["raw_hashes"],
        "active_bundle":artifact,"distances":list(PROBE),
        "scope":"Preserve original reciprocal touched RoPE plane support, use one shared Q log scale and its "
                "opposite K log scale across each two-coordinate plane. The sign follows the original changed "
                "coordinate with larger actual BF16 squared displacement. Deterministically bracket each "
                "plane's actual BF16 energy with two candidate magnitudes. Greedily choose descending "
                "energy increments to match the original layer energy, with one final nearest overshoot option.",
        "bracket":{"log_magnitude_upper":1,"steps":32},
        "evaluation":"Post-hoc only on the previously scored 20 GSM + 12 MBPP questions; zero tokens, labels "
                     "or forwards used to construct the control. Use precisely the frozen original native evaluator.",
    }
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        if READ(PLAN)!=plan:
            raise ValueError("Commuting-null protocol changed")
    else:
        write_json(PLAN,plan)
    return plan


def parsed_pair(tensors,keys):
    words=[tensors[k] for k in keys]
    if any(x.dtype!=torch.bfloat16 or x.shape!=(4096,) for x in words):
        raise ValueError("Expected same-shape native BF16 gains for 32 full rotary heads")
    return torch.stack(words).reshape(2,32,2,64).double()


def apply(base, logs, sign):
    exponent=(logs*sign).unsqueeze(1)
    return torch.stack((base[0]*exponent.exp(),base[1]*(-exponent).exp()))


def displacement(words,base):
    return (words.double()-base).square().sum((0,2))


def bounds(base, target, sign, active, cfg):
    zero=torch.zeros_like(target)
    lo,hi=zero.clone(),active.double()*cfg["log_magnitude_upper"]
    if not (displacement(apply(base,hi,sign).bfloat16(),base)>=target).all():
        raise ValueError("Magnitude upper bound does not cover the frozen layer target")
    for _ in range(cfg["steps"]):
        middle=(lo+hi)/2
        under=displacement(apply(base,middle,sign).bfloat16(),base)<=target
        lo,hi=torch.where(under,middle,lo),torch.where(under,hi,middle)
    low=displacement(apply(base,lo,sign).bfloat16(),base)
    high=displacement(apply(base,hi,sign).bfloat16(),base)
    if not ((low<=target)&(high>=target)).all():
        raise ValueError("Expected adjacent BF16 levels bracketing each plane's actual dose")
    return lo,hi,low,high


def choose_level(want,lo,hi,low,high):
    increments=(high-low).flatten()
    remaining=float((want-low).sum())
    chosen=torch.zeros_like(increments,dtype=torch.bool)
    for j in torch.argsort(increments,descending=True,stable=True).tolist():
        step=float(increments[j])
        if 0<step<=remaining:
            chosen[j]=True
            remaining-=step
    eligible=(~chosen)&(increments>remaining)&(increments<2*remaining)
    if eligible.any():
        error=torch.where(eligible,increments-remaining,float("inf"))
        chosen[int(error.argmin())]=True
    return torch.where(chosen.view_as(lo),hi,lo)


def phase(original_pair,candidate,omega):
    return original.phase_proxy([v.flatten() for v in original_pair],
                                [v.flatten() for v in candidate],omega)


def layer_null(base,active_gain,omega,cfg):
    shifted=active_gain-base
    dose=displacement(active_gain,base)
    touched=dose!=0
    if touched[:,:32].any():
        raise ValueError("Active reciprocal artifact changes a forbidden high-frequency plane")
    dominant=shifted.square().sum(0).argmax(dim=1,keepdim=True)
    signal=((shifted[0]*base[0])-(shifted[1]*base[1])).gather(1,dominant).squeeze(1)
    sign=torch.where(signal>=0,1.,-1.)
    lo,hi,low,high=bounds(base,dose,sign,touched,cfg)
    amplitude=choose_level(dose,lo,hi,low,high)
    real=apply(base,amplitude,sign)
    physical=real.bfloat16()
    new=displacement(physical,base)
    if not torch.equal(new!=0,touched):
        raise ValueError("Physical support differs from the original touched planes")
    reference=phase(base,active_gain,omega)
    null=phase(base,physical,omega)
    real_error=phase(base,real,omega)
    if max(real_error)>1e-14:
        raise ValueError("Shared log scale did not commute with rotary multiplication in FP64")
    target=float(dose.sum())
    actual=float(new.sum())
    row={"target_squared_displacement":target,"actual_squared_displacement":actual,
         "relative_layer_dose_error":abs(actual-target)/max(target,1e-18),
         "relative_per_plane_dose_l1":float((new-dose).abs().sum())/max(target,1e-18),
         "active_bf16_relative_coefficients":reference,"null_bf16_relative_coefficients":null,
         "null_real_relative_coefficients":real_error,"touched_planes":int(touched.sum()),
         "changed_bf16_gain_values":int((physical.double()!=base).sum()),
         "log_magnitude_max":float(amplitude.max())}
    return physical,row


@torch.inference_mode()
def build(plan):
    if RECEIPT.exists():
        record=READ(RECEIPT)
        verify(PLAN,record["protocol_sha256"])
        verify(Path(record["weights"]["path"]),record["weights"]["sha256"])
        return record
    original_path=Path(plan["parent"])
    bundle=plan["active_bundle"]
    parent_file=original_path/"model.safetensors"
    verify(parent_file,plan["parent_weights_sha256"])
    config=AutoConfig.from_pretrained(original_path,local_files_only=True)
    global_freq=Olmo3RotaryEmbedding(config,device="cpu").inv_freq
    local_config=olmo_sliding_rotary_config(config)
    local_freq=Olmo3RotaryEmbedding(local_config,device="cpu").inv_freq if local_config else global_freq
    reference=load_file(bundle["path"])
    layers,output=[],{}
    with safe_open(parent_file,framework="pt",device="cpu") as file:
        for i,kind in enumerate(config.layer_types):
            keys=[f"model.layers.{i}.self_attn.{side}_norm.weight" for side in ("q","k")]
            base=parsed_pair({p:file.get_tensor(p) for p in keys},keys)
            active=parsed_pair(reference,keys)
            out,row=layer_null(base,active,local_freq if kind=="sliding_attention" else global_freq,plan["bracket"])
            layers.append({"layer":i+1,"frequency_type":kind,**row})
            output.update({k:v.flatten() for k,v in zip(keys,out,strict=True)})
    if set(output)!=set(reference) or len(output)!=64:
        raise ValueError("Expected only 64 native Q/K gain tensors")
    ART.mkdir(parents=True,exist_ok=True)
    path=ART/"commuting_null.safetensors"
    if path.exists():
        raise FileExistsError(path)
    save_file(output,path)
    saved=load_file(path)
    if not all(out.view(torch.int16).equal(saved[name].view(torch.int16)) for name,out in output.items()):
        raise ValueError("Raw BF16 gain bytes changed at serialization")
    record={"protocol_sha256":sha(PLAN),"weights":{"path":str(path),"sha256":sha(path)},
            "parameters":plan["parameters"],"construction_inputs":0,"construction_forwards":0,
            "layers":layers,"target_squared_displacement":sum(x["target_squared_displacement"] for x in layers),
            "actual_squared_displacement":sum(x["actual_squared_displacement"] for x in layers),
            "maximum_relative_layer_dose_error":max(x["relative_layer_dose_error"] for x in layers),
            "median_relative_layer_dose_error":median(x["relative_layer_dose_error"] for x in layers),
            "touched_planes":sum(x["touched_planes"] for x in layers),
            "changed_bf16_gain_values":sum(x["changed_bf16_gain_values"] for x in layers),
            "max_real_relative_coefficient_error":max(max(x["null_real_relative_coefficients"]) for x in layers),
            "active_bf16_coefficients_median":[median(x["active_bf16_relative_coefficients"][i] for x in layers) for i in range(len(PROBE))],
            "null_bf16_coefficients_median":[median(x["null_bf16_relative_coefficients"][i] for x in layers) for i in range(len(PROBE))],
            "null_bf16_coefficients_max":[max(x["null_bf16_relative_coefficients"][i] for x in layers) for i in range(len(PROBE))]}
    write_json(RECEIPT,record)
    print("physical matched null", {k:record[k] for k in ("target_squared_displacement","actual_squared_displacement",
          "maximum_relative_layer_dose_error","touched_planes","null_bf16_coefficients_median")},flush=True)
    return record


def report(plan):
    raw=RAW/"commuting_null.json"
    derived=READ(raw)
    verify(PLAN,derived["protocol_sha256"])
    references={r:READ(original.RAW/f"{r}.json")["rows"] for r in original.ROLES}
    arms={**references,"commuting_null":derived["rows"]}
    reports,items=completion.summarize(plan,arms,ROLES)
    differences={}
    ids=[it["row"]["id"] for it in plan["cohort"]]
    for metric in reports:
        by_task={}
        for task in ("gsm_diag","mbpp_diag"):
            sample=[k for k in ids if items["donor_only"][k]["task"]==task]
            by_task[task]=np.array([[items[r][k][metric] for k in sample] for r in ROLES])
        point,replay=bootstrap(by_task,*plan["bootstrap"])
        j,i=ROLES.index("commuting_null"),ROLES.index("donor_only")
        differences[metric]=paired(point["specialty"][j]-point["specialty"][i],
                                   replay["specialty"][j]-replay["specialty"][i])
    changed={}
    for baseline in ("donor_only","reciprocal"):
        changed[baseline]={}
        for task in ("gsm_diag","mbpp_diag"):
            changed[baseline][task]=[a["id"] for a,b in zip(arms["commuting_null"],arms[baseline],strict=True)
                                      if a["task"]==task and a["generated"]!=b["generated"]]
    write_json(RESULT,{"protocol_sha256":sha(PLAN),"construction_sha256":sha(RECEIPT),"raw_sha256":sha(raw),
               "post_hoc":True,"scored":reports,"null_vs_donor":differences,"items":items,"generated_changes":changed,
               "raw_math_count":{r:sum(x["raw"] for x in rows if x["task"]=="gsm_diag") for r,rows in arms.items()}})
    print("posthoc scores", {k:v["raw_count"] for k,v in reports.items()}, "null vs donor",differences,flush=True)


@torch.inference_mode()
def run(device):
    plan=freeze()
    receipt=build(plan)
    if (RAW/"commuting_null.json").exists():
        raise FileExistsError(RAW/"commuting_null.json")
    torch.cuda.set_device(device)
    tok=Tokenizer.from_file(plan["settings"]["tokenizer"])
    original_file=Path(plan["parent"])/"model.safetensors"
    verify(original_file,plan["parent_weights_sha256"])
    model=load_checkpoint(Path(plan["parent"]),device)
    if sum(t.numel() for t in model.parameters())!=plan["parameters"]:
        raise ValueError("Native model physical parameter count changed")
    original.install(model,receipt["weights"])
    keep_raw,keep_plan=original.RAW,original.PLAN
    try:
        original.RAW,original.PLAN=RAW,PLAN
        original.native_generate(model,plan,tok,"commuting_null")
    finally:
        original.RAW,original.PLAN=keep_raw,keep_plan
    report(plan)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","build","run","report"))
    cli.add_argument("--device",default="cuda:2")
    args=cli.parse_args()
    if args.action=="run":
        run(torch.device(args.device))
    else:
        plan=freeze()
        if args.action=="build":
            build(plan)
        elif args.action=="report":
            report(plan)
