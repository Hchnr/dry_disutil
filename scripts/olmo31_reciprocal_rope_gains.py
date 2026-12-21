"""Test relative-position selective, same-shape OLMo Q/K gain transport."""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from compression_nll import load_checkpoint
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope, olmo_sliding_rotary_config
from drydistill.query_compact import PROJECTION_CONFIGS
from scripts import eval_olmo31_donor_topology_factorial as prior
from scripts import olmo31_body_window_causal_gate as body
from scripts import olmo31_first_fork_state_patch as gen
from scripts import olmo31_numeric_gain_transfer as teachers
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

NAME = "olmo31_reciprocal_rope_gains"
REPORT = REPORTS / NAME
PLAN = REPORT / "protocol.json"
RAW = Path("results/ifeval_fusion") / NAME
ART = Path("/tmp/dry_disutil_20261218") / NAME
ROLES = ("donor_only","reciprocal","equal_uniform","code31","math31")
SEED = 20261219
DISTANCES = (0, 8, 32, 128, 512, 1024)


def read(path):
    return gen.read(path)


def checked():
    lock=read(PLAN)
    for name,digest in lock["sources"].items():
        verify(Path(name),digest)
    return lock


def freeze():
    if PLAN.exists():
        return checked()
    old=read(prior.LOCK)
    sample=read(body.PLAN)
    blind=sorted((dict(x, shared=[], split=0) for x in sample["blind"]),key=lambda x:x["row"]["task"]!="gsm_diag")
    if len(blind)!=32 or len({x["row"]["id"] for x in blind})!=32 or sum(x["row"]["task"]=="gsm_diag" for x in blind)!=20:
        raise ValueError("Unexpected previously unopened reserve")
    terms=[f'"{x["row"]["id"]}"'.encode() for x in blind]
    later_files=[]
    for suffix in ("*.json","*.jsonl"):
        for file in RAW.parent.rglob(suffix):
            if file.stat().st_mtime_ns < body.PLAN.stat().st_mtime_ns:
                continue
            contents=file.read_bytes()
            if any(term in contents for term in terms):
                raise ValueError(f"Previously reserved item already has result {file}")
            later_files.append(file)
    p=Path(old["parent"])
    stock_tokenizer=Path(sample["settings"]["tokenizer"])
    if sha(p/"tokenizer.json") != sha(stock_tokenizer):
        raise ValueError("Donor artifact tokenizer byte differs from reserved prompt source")
    path=prior.native.COMPACT/"config.json"
    qk=prior.receipt("qk")
    verify(prior.LOCK,read(qk)["protocol_sha256"])
    sources=[Path(__file__),body.PLAN,prior.LOCK,prior.PARENT_RECEIPT,qk,path,stock_tokenizer,
             p/"config.json",p/"tokenizer.json",Path(gen.__file__),Path(teachers.__file__),
             *(gen.evaluation.folder(r)/"source.json" for r in ("code31","math31")),
             Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),
             Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"),*later_files]
    proof={"sources":{str(p):sha(p) for p in sorted(set(sources))},
           "cohort":blind,"settings":sample["settings"],"bootstrap":[10000,SEED],
           "parent":str(p),"parent_weights_sha256":old["parent_weights"],"parameters":old["parameters"],
           "legacy_mask_config":str(path),"distance_proxy":DISTANCES,"checked_recent_result_files":len(later_files),
           "design":"Project the previous log-half Q/K masks into reciprocal Q/K scale within a head coordinate and antisymmetry within a RoPE plane. Restrict to the slowest half of the 64 planes. Use original amplitude (log(2)). Tested in native BF16, with exact original parameters, independently held unscored 20 GSM author-train plus 12 authored reference-verified programs. Source curves/teacher candidates are fixed.",
           "control":"Original attenuation mask with a scalar per layer, solving only for each layer actual G_Q plus G_K BF16 squared displacement to equal the reciprocal model. Donor-only, stock Code3.1, and stock Math3.1 references. No fitting tokens, gradients or new rollout use in export.",
           "promotion":"Strict math requires expected explicit answer and true EOS, and code requires execution. Require a positive paired 95% lower bound vs resampled best stock teacher on equal-task strict mean; plus positive strict-mean point estimate vs same-dose and unmodified donor, and code passes no fewer than Code3.1. No formal or utility run unless all hold. Original formal admission thresholds remain fixed."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,proof)
    print("locked",sha(PLAN),"unused cohort",len(blind),"recent outputs audited",len(later_files),flush=True)
    return proof


def selected_gains(model, old_cfg):
    for i,layer in enumerate(model.model.layers):
        value=[]
        for kind,field in PROJECTION_CONFIGS.items():
            gain=getattr(layer.self_attn,f"{kind}_norm").weight
            mask=torch.ones_like(gain,dtype=torch.bool)
            mask[old_cfg[field][i]["keep"]]=False
            value.append((gain,mask,f"model.layers.{i}.self_attn.{kind}_norm.weight"))
        yield layer,value


def norm2(change):
    return sum(float(x.square().sum()) for x in change)


def uniform(orig, masks, target):
    lo,hi=0.,.99
    proposal=None
    for _ in range(25):
        x=(lo+hi)/2
        proposal=[torch.where(mask,g*(1-x),g).bfloat16() for g,mask in zip(orig,masks,strict=True)]
        dose=norm2([w.float()-g for w,g in zip(proposal,orig,strict=True)])
        if abs(dose-target)<=.002*target:
            break
        if dose<target:
            lo=x
        else:
            hi=x
    if abs(dose-target)>.005*max(target,1e-12):
        raise ValueError(f"Could not physically match layer dose {dose} vs {target}")
    return proposal,dose,x


def phase_proxy(orig, changed, omega):
    """Scale only the Q/K gain-RoPE bilinear coefficient in standardized projected space."""
    def products(gs):
        q,k=[x.reshape(32,2,-1).double() for x in gs]
        return torch.stack((q[:,0]*k[:,0],q[:,1]*k[:,1],q[:,0]*k[:,1],q[:,1]*k[:,0]))
    a,b=products(orig),products(changed)
    angle=torch.tensor(DISTANCES,dtype=torch.float64,device=omega.device)[:,None]*omega.double()[None]
    w=torch.stack((angle.cos().square(),angle.cos().square(),angle.sin().square(),angle.sin().square()),dim=1)
    return ((w*(b-a).square().sum(1)).sum((1,2))/(w*a.square().sum(1)).sum((1,2))).sqrt().tolist()


@torch.inference_mode()
def construct(model, plan):
    from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

    cfg=read(Path(plan["legacy_mask_config"]))
    local=olmo_sliding_rotary_config(model.config)
    local_freq=Olmo3RotaryEmbedding(local,device=model.device).inv_freq if local else None
    global_freq=model.model.rotary_emb.inv_freq
    stock,rec,ctl,stats={},{},{},[]
    for layer,columns in selected_gains(model,cfg):
        gains,masks,keys=zip(*columns,strict=True)
        if any(g.dtype!=torch.bfloat16 or g.shape!=(4096,) for g in gains):
            raise ValueError("Expected physical BF16 full head gains")
        originals=[g.float() for g in gains]
        q,k=[m.view(32,2,64).float() for m in masks]
        # Orthogonally project source log steps (-log(2))*[q,k] into (d,-d).
        logd=(k-q)*(.5*np.log(2.))
        logd=.5*(logd-logd.flip(1))
        logd[:,:,:32]=0.
        d=logd.flatten()
        words=[originals[0]*d.exp(),originals[1]*(-d).exp()]
        candidates=[g.bfloat16() for g in words]
        initial_match=torch.allclose(words[0]*words[1],originals[0]*originals[1],rtol=4e-7,atol=2e-8)
        if not initial_match:
            raise ValueError("FP32 reciprocal diagonal coefficient conservation failed")
        target=norm2([w.float()-g for w,g in zip(candidates,originals,strict=True)])
        if target==0.:
            twins,actual,x=[g.bfloat16() for g in originals],0.,0.
        else:
            twins,actual,x=uniform(originals,masks,target)
        freq=local_freq if local_freq is not None and layer.self_attn.attention_type=="sliding_attention" else global_freq
        stats.append({"reciprocal_bf16_squared":target,"uniform_bf16_squared":actual,"uniform_fraction":x,
                      "relative_dose_error":abs(actual-target)/max(target,1e-12),
                      "reciprocal_relative_phase_proxy":phase_proxy(originals,candidates,freq),
                      "uniform_relative_phase_proxy":phase_proxy(originals,twins,freq),
                      "changed_float_direction_coordinates":int((d!=0).sum()),
                      "frequency_type":layer.self_attn.attention_type})
        for key,gain,a,b in zip(keys,gains,candidates,twins,strict=True):
            stock[key]=gain.detach().cpu()
            rec[key]=a.cpu()
            ctl[key]=b.cpu()
    if len(stock)!=64:
        raise ValueError("Wrong physical gain count")
    ART.mkdir(parents=True,exist_ok=True)
    saved={}
    for role,state in (("reciprocal",rec),("equal_uniform",ctl)):
        artifact=ART/f"{role}.safetensors"
        save_file(state,artifact)
        saved[role]={"path":str(artifact),"sha256":sha(artifact)}
    write_json(REPORT/"construction.json",{"protocol_sha256":sha(PLAN),"parent_weights_sha256":plan["parent_weights_sha256"],
               "physically_changed_weights":saved,"parameters":plan["parameters"],"new_example_count":0,
               "calibration_tokens":0,"forwards":0,"backward":0,"layers":stats,
               "score_proxy":"Relative Frobenius difference of diag(g_Q) R(distance) diag(g_K), independently scaled post-RMS query/key coordinates. Each layer uses native local or global inverse frequency."})
    print("built BF16 gain bundles",saved,"dose errors",max(x["relative_dose_error"] for x in stats),flush=True)
    return saved


def install(model, info):
    path=Path(info["path"])
    verify(path,info["sha256"])
    gains=load_file(path)
    for i,layer in enumerate(model.model.layers):
        for kind in PROJECTION_CONFIGS:
            key=f"model.layers.{i}.self_attn.{kind}_norm.weight"
            w=getattr(layer.self_attn,f"{kind}_norm").weight
            w.copy_(gains.pop(key))
    if gains:
        raise ValueError("Unexpected state beyond native Q/K gains")


def native_generate(model, plan, tok, role):
    cases=plan["cohort"]
    context=((max(len(x["ids"])+x["limit"] for x in cases)+63)//64)*64
    with olmo_layer_rope(model),decoder_layer_rope():
        decoder=Decoder(model,batch=16,context=context)
        check=decoder.verify(cases[0]["ids"][:48])
        if not all(check["top1"]):
            raise ValueError("Native cached preflight failed")
        rows=gen.decode_batches(model,decoder,tok,cases,{},plan["settings"]["stops"],role,{})
    if [r["id"] for r in rows]!=[x["row"]["id"] for x in cases]:
        raise ValueError("Generation order or cohort changed")
    RAW.mkdir(parents=True,exist_ok=True)
    write_json(RAW/f"{role}.json",{"protocol_sha256":sha(PLAN),"parameters":plan["parameters"],"preflight":check,"rows":rows})
    print("saved",role,len(rows),flush=True)
    del decoder
    torch.cuda.empty_cache()


@torch.inference_mode()
def run():
    plan=checked()
    verify(Path(plan["parent"])/"model.safetensors",plan["parent_weights_sha256"])
    tok=Tokenizer.from_file(plan["settings"]["tokenizer"])
    model=load_checkpoint(Path(plan["parent"]),"cuda:5")
    if sum(w.numel() for w in model.parameters())!=plan["parameters"]:
        raise ValueError("Native parameter count changed")
    built=construct(model,plan)
    for role in ROLES:
        if (RAW/f"{role}.json").exists():
            verify(PLAN,read(RAW/f"{role}.json")["protocol_sha256"])
            continue
        if role in built:
            install(model,built[role])
        if role=="code31":
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model=teachers.load(role)
        if role=="math31":
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model=teachers.load(role)
        native_generate(model,plan,tok,role)
    report()


def report():
    plan=checked()
    rows={}
    for role in ROLES:
        result=read(RAW/f"{role}.json")
        verify(PLAN,result["protocol_sha256"])
        rows[role]=result["rows"]
    vals={task:np.array([[r["strict"] for r in rows[role] if r["task"]==task] for role in ROLES])
          for task in ("gsm_diag","mbpp_diag")}
    scores,draws=bootstrap(vals,*plan["bootstrap"])
    point,r=scores["specialty"],draws["specialty"]
    comps={"strongest_stock":paired(point[1]-max(point[3],point[4]),r[1]-np.maximum(r[3],r[4])),
           "equal_uniform":paired(point[1]-point[2],r[1]-r[2]),
           "donor_only":paired(point[1]-point[0],r[1]-r[0])}
    gate=comps["strongest_stock"]["paired_95_pp"][0]>0 and comps["equal_uniform"]["estimate_pp"]>0 and comps["donor_only"]["estimate_pp"]>0 and scores["mbpp_diag"][1]>=scores["mbpp_diag"][3]
    out={"protocol_sha256":sha(PLAN),"phase_gate_passed":bool(gate),"strict_counts":
         {t:dict(zip(ROLES,map(int,a.sum(1)),strict=True)) for t,a in vals.items()},
         "raw_math_counts":{role:sum(r["raw"] for r in rs if r["task"]=="gsm_diag") for role,rs in rows.items()},
         "specialty_strict_percent":dict(zip(ROLES,map(float,point),strict=True)),"comparisons":comps,
         "raw_hashes":{role:sha(RAW/f"{role}.json") for role in ROLES}}
    write_json(REPORT/"results.json",out)
    print("results",out,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","run","report"))
    args=parser.parse_args()
    {"freeze":freeze,"run":run,"report":report}[args.stage]()
