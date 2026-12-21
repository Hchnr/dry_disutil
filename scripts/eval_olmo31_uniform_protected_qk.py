"""Protect every reciprocal RoPE plane in a physical weight-only Q/K compression."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.query_compact import PROJECTION_CONFIGS, CompactProjection, query_weights, read_weights
from scripts import eval_olmo31_late_uniform_formal as existing
from scripts import eval_olmo31_topology_formal as official
from scripts import score_olmo31_reciprocal_utility as common
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

NAME = "uniform_reciprocal_protected_qk"
REPORT = existing.uniform.REPORT / "protected_qk"
ART = existing.uniform.ART / NAME
RAW = existing.uniform.RAW / "protected_qk"
DESIGN = REPORT / "design.json"
BUILD = REPORT / "checkpoint.json"
FORMAL, UTILITY = REPORT / "formal", REPORT / "utility"
FORMAL_LOCK, UTILITY_LOCK = FORMAL / "protocol.json", UTILITY / "protocol.json"
PRE = REPORT / "native_preflight.json"
MASK = Path("artifacts/query_compact_frontier/plane_moment_qk_only_5_r9")
BASE_COMMON_LOCK = common.LOCK
BASE_FORMAL = existing.LOCK
CANDIDATE = "uniform_reciprocal"
PARENT = "uniform_donor"
TASKS = ("gsm8k", "humaneval")
read = existing.read


def verified(path):
    p = read(path)
    for f, h in p["sources"].items():
        verify(Path(f), h)
    return p


def weight_path(role):
    return Path(read(existing.uniform.receipt(role))["path"])


def gates_changed(a, b, layer):
    keys = [f"model.layers.{layer}.self_attn.{kind}_norm.weight" for kind in PROJECTION_CONFIGS]
    delta = torch.stack([a.get_tensor(k) != b.get_tensor(k) for k in keys]).reshape(2, 32, 2, 64)
    planes = delta.any(dim=(0, 2))
    per_gain = planes[:, None, :].expand(32, 2, 64).reshape(-1)
    return per_gain, planes, int(delta.sum())


def freeze_design():
    if DESIGN.exists():
        return verified(DESIGN)
    prior = existing.freeze()
    mechanism = read(existing.uniform.LOCK)
    primitive = read(MASK/"mapping.json")
    shape = read(MASK/"config.json")
    child, donor = weight_path(CANDIDATE), weight_path(PARENT)
    paths = [Path(__file__), existing.uniform.LOCK, BASE_FORMAL, existing.REPORT/"scores.json",
             existing.uniform.receipt(CANDIDATE), existing.uniform.receipt(PARENT), existing.uniform.REPORT/"dose.json",
             MASK/"config.json", MASK/"mapping.json", Path("src/drydistill/query_compact.py"),
             Path("src/drydistill/width_search.py"), Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/olmo_rope.py"), Path("scripts/compression_nll.py")]
    for role, folder in ((CANDIDATE,child),(PARENT,donor)):
        info=read(existing.uniform.receipt(role))
        verify(existing.uniform.LOCK,info["protocol_sha256"])
        verify(existing.uniform.receipt(role),prior["candidates"][role]["receipt_sha256"])
        if info["weights_sha256"]!=prior["candidates"][role]["weights_sha256"]:
            raise ValueError("Mask must target the exact formal full-size arm")
        for f, key in (("config.json","native_config_sha256"),("tokenizer.json","tokenizer_sha256")):
            verify(folder/f,info[key])
            paths.append(folder/f)
    verify(child/"tokenizer.json", sha(donor/"tokenizer.json"))
    cfg=read(child/"config.json")
    if (cfg["model_type"],cfg["hidden_size"],cfg["num_attention_heads"],cfg["num_key_value_heads"],
        cfg["num_hidden_layers"],cfg["attention_bias"]) != ("olmo3",4096,32,32,32,False):
        raise ValueError("Expected stock 7B OLMo MHA packing and RoPE half ordering")
    plans={key:[] for key in PROJECTION_CONFIGS.values()}
    geometry=[]
    restored=0
    gain_changed=0
    net=0
    w_name="model.safetensors"
    with safe_open(child/w_name,framework="pt",device="cpu") as fused, safe_open(donor/w_name,framework="pt",device="cpu") as base:
        for i in range(32):
            block,planes,changed=gates_changed(fused,base,i)
            row={"protected_planes":[[int(j),int(k)] for j,k in planes.nonzero().tolist()],
                 "changed_gain_coordinates":changed,"projections":{}}
            gain_changed+=changed
            for kind,key in PROJECTION_CONFIGS.items():
                spec=shape[key][i]
                if spec["rank"]!=9 or not spec["diagonal"]:
                    raise ValueError("The successful prior mask must use the fixed 8+1 repair")
                old=torch.ones(4096,dtype=torch.bool)
                old[spec["keep"]]=False
                remove=old & ~block
                recovered=int((old & block).sum())
                n=int(remove.sum())
                if n<=9 or bool((remove & block).any()):
                    raise ValueError("A mask would discard protected coordinates or fail to compress")
                plans[key].append({"keep":(~remove).nonzero().flatten().tolist(),"rank":9,"diagonal":True})
                row["projections"][kind]={"removed":n,"protected_restored":recovered}
                restored+=recovered
                net+=n-9
            geometry.append(row)
    full=prior["parameters"]
    expected=full-net*cfg["hidden_size"]
    fraction=100*(full-expected)/full
    if net!=primitive["net_removed_qk_rows"]-restored or gain_changed!=4204:
        raise ValueError("Unexpected relation between original mask and physical reciprocal mechanism")
    if fraction<=4.:
        raise ValueError("Protection leaves less than the required physical reduction")
    plan={"sources":{str(f):sha(f) for f in paths},
          "parents":{"fused":str(child),"unattenuated":str(donor)},
          "parent_weights":{r:prior["candidates"][r]["weights_sha256"] for r in (CANDIDATE,PARENT)},
          "baseline_mask_weights_sha256":primitive["model_sha256"],"seed":primitive["seed"],"config":plans,
          "protected_layers":geometry,"protected_plane_count":sum(len(x["protected_planes"]) for x in geometry),
          "changed_gain_coordinates":gain_changed,"restored_originally_deleted_rows":restored,
          "net_removed_projection_rows":net,"parameters":expected,"original_parameters":full,
          "physical_reduction_percent":fraction,"declared_promotion_threshold_percent":4.,
          "new_calibration_tokens":0,"new_model_forwards_for_build":0,"new_backward_steps":0,
          "inherited_donor":mechanism["inherited_fitting"],
          "scope":"Preserve both RoPE halves for both Q and K wherever any actually realized BF16 gain differs from the uniform donor. "
                  "Remove the remaining rows from the successful pure Q/K OLMo3 mask; rebuild 8 sketch rows plus 1 diagonal "
                  "denominator row per projection from this fused checkpoint. No reallocation, evaluation selection, V/O changes, "
                  "FFN changes or tokenizer changes. Test original common 14256 and original specialty 1483 if physical reduction exceeds 4%."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(DESIGN,plan)
    print("frozen protected physical Q/K",sha(DESIGN),expected,fraction,restored,flush=True)
    return plan


@torch.inference_mode()
def build(device):
    p=freeze_design()
    if BUILD.exists():
        receipt=read(BUILD)
        verify(DESIGN,receipt["design_sha256"])
        verify(ART/"model.safetensors",receipt["weights_sha256"])
        return
    begin=monotonic()
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    fused=Path(p["parents"]["fused"])
    donor=Path(p["parents"]["unattenuated"])
    for role,path in ((CANDIDATE,fused),(PARENT,donor)):
        verify(path/"model.safetensors",p["parent_weights"][role])
    weights=read_weights(fused)
    config=read(fused/"config.json")
    allowed=set()
    change=[]
    for kind,key in PROJECTION_CONFIGS.items():
        config[key]=p["config"][key]
        for layer,spec in enumerate(config[key]):
            prefix=f"model.layers.{layer}.self_attn.{kind}"
            mat,gain=f"{prefix}_proj.weight",f"{prefix}_norm.weight"
            original,original_gain=weights[mat],weights[gain]
            erase=torch.ones(4096,dtype=torch.bool,device=device)
            erase[spec["keep"]]=False
            packed,zeroed,indices=query_weights(original.to(device),original_gain.to(device),erase,9,p["seed"]+layer,True)
            kept=indices.cpu()
            if kept.tolist()!=spec["keep"] or not torch.equal(packed[:-9].cpu(),original[kept]) or not torch.equal(zeroed.cpu()[kept],original_gain[kept]):
                raise ValueError("Kept rows or BF16 gains changed when fitting repair")
            if int(torch.count_nonzero(zeroed[erase])) or not bool(torch.isfinite(packed[-9:]).all()):
                raise ValueError("Invalid deleted gain or denominator sketch")
            weights[mat],weights[gain]=packed.cpu().contiguous(),zeroed.cpu().contiguous()
            allowed.update((mat,gain))
            change.append({"layer":layer+1,"projection":kind,"keep":len(kept),"sketch":9,"removed":4096-len(kept),
                           "kept_bf16_rows_and_gains_exact":True})
        print("rebuilt using target weights",kind,len(config[key]),flush=True)
    if (len(weights)!=355 or sum(v.numel() for v in weights.values())!=p["parameters"]
            or any(v.dtype!=torch.bfloat16 for v in weights.values())):
        raise ValueError("The exported physical tensor inventory has wrong parameters or dtype")
    digest=write_student(weights,config,fused,ART)
    copyfile(fused/"chat_template.jinja",ART/"chat_template.jinja")
    exact=0
    with safe_open(ART/"model.safetensors",framework="pt",device="cpu") as child,             safe_open(fused/"model.safetensors",framework="pt",device="cpu") as src,             safe_open(donor/"model.safetensors",framework="pt",device="cpu") as parent:
        if set(child.keys())!=set(src.keys()) or any(
                not torch.equal(child.get_tensor(k),weights[k] if k in allowed else src.get_tensor(k)) for k in child.keys()):
            raise ValueError("Reopened checkpoint differs from intended state or modifies untouched tensors")
        for i in range(32):
            blocked,planes,_=gates_changed(src,parent,i)
            if [[int(j),int(k)] for j,k in planes.nonzero().tolist()]!=p["protected_layers"][i]["protected_planes"]:
                raise ValueError("Saved protection differs from actual gains")
            for kind,key in PROJECTION_CONFIGS.items():
                prefix=f"model.layers.{i}.self_attn.{kind}"
                w,g=f"{prefix}_proj.weight",f"{prefix}_norm.weight"
                kept=torch.tensor(config[key][i]["keep"])
                mapped=blocked[kept]
                if int(mapped.sum())!=int(blocked.sum()) or not torch.equal(
                        child.get_tensor(w)[:-9][mapped],src.get_tensor(w)[blocked]
                ) or not torch.equal(child.get_tensor(g)[blocked],src.get_tensor(g)[blocked]):
                    raise ValueError("An actual protected coordinate did not survive disk export")
                exact+=int(blocked.sum())
    if exact!=4*p["protected_plane_count"]:
        raise ValueError("Expected four exact protected coordinates per plane")
    verify(ART/"tokenizer.json",sha(fused/"tokenizer.json"))
    proof={"design_sha256":sha(DESIGN),"fused_source_sha256":p["parent_weights"][CANDIDATE],
           "unattenuated_source_sha256":p["parent_weights"][PARENT],"path":str(ART),"weights_sha256":digest,
           "config_sha256":sha(ART/"config.json"),"tokenizer_sha256":sha(ART/"tokenizer.json"),
           "parameters":p["parameters"],"parent_parameters":p["original_parameters"],
           "physical_reduction_percent":p["physical_reduction_percent"],"native_tensors_audited":355,
           "bit_identical_untouched_tensors":355-len(allowed),"protected_planes":p["protected_plane_count"],
           "bit_identical_protected_projection_rows_and_gains":exact,"projection_audit":change,
           "bf16":True,"model_forwards_for_construction":0,"new_calibration_tokens":0,"seconds":monotonic()-begin}
    write_json(BUILD,proof)
    print("ready real protected checkpoint",digest,p["parameters"],exact,"seconds",round(proof["seconds"],1),flush=True)


def freeze_formal():
    if FORMAL_LOCK.exists():
        return verified(FORMAL_LOCK)
    design=freeze_design()
    info=read(BUILD)
    verify(DESIGN,info["design_sha256"])
    old=read(BASE_FORMAL)
    prior_report=read(existing.REPORT/"scores.json")
    verify(BASE_FORMAL,prior_report["protocol_sha256"])
    _,digest,cases=official.prompt_batches(old["settings"],old["expected_ids"])
    tokenizer=Tokenizer.from_file(str(ART/"tokenizer.json"))
    if digest!=old["prompt_sha256"] or len(cases)!=1483 or any(
        ids!=tokenizer.encode(text,add_special_tokens=False).ids for _,ids,_,text in cases
    ):
        raise ValueError("Original full evaluation prompts, token IDs or limits changed")
    full=existing.RAW/f"{CANDIDATE}.json"
    d=read(full)
    verify(full,prior_report["raw_sha256"][CANDIDATE])
    verify(BASE_FORMAL,d["protocol_sha256"])
    verify(existing.uniform.receipt(CANDIDATE),d["checkpoint_sha256"])
    archived=old["paired_teacher_sources"]
    for refs in old["controls"].values():
        for f,h in refs.items():
            verify(Path(f),h)
    sources=(Path(__file__),Path(official.__file__),DESIGN,BUILD,BASE_FORMAL,existing.REPORT/"scores.json",full,
             existing.uniform.receipt(CANDIDATE),ART/"config.json",ART/"tokenizer.json",
             Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"),Path("src/drydistill/generation_report.py"),
             Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),
             Path("data/diagnostics/gsm8k.jsonl"),Path("data/diagnostics/humaneval.jsonl"))
    for name,h in old["settings"]["scorer_hashes"].items():
        verify(Path("src/drydistill")/name,h)
    p={**{k:old[k] for k in ("settings","expected_ids","prompt_sha256","bootstrap","controls")},
       "sources":{str(f):sha(f) for f in sources},"parameters":design["parameters"],
       "candidates":{NAME:{"receipt_sha256":sha(BUILD),"weights_sha256":info["weights_sha256"],
                           "config_sha256":info["config_sha256"]}},
       "paired_teacher_sources":archived,"same_full_fused":{"path":str(full),"sha256":sha(full),
                           "weights_sha256":info["fused_source_sha256"],"receipt_sha256":sha(existing.uniform.receipt(CANDIDATE))},
       "scope":"Full original 1,319 GSM8K and 164 HumanEval, no tuning. Pair against original full Code3.1 and Math3.1 "
               "and the exact successful full rounded uniform reciprocal parent. Original raw math plus execution is primary, "
               "EOS-qualified math plus execution separately reported."}
    FORMAL.mkdir(parents=True,exist_ok=True)
    write_json(FORMAL_LOCK,p)
    print("locked same original 1483 on protected compact Q/K",sha(FORMAL_LOCK),flush=True)
    return p


def freeze_utility():
    if UTILITY_LOCK.exists():
        p=verified(UTILITY_LOCK)
        for f,h in p["reference_outputs"].items():
            verify(Path(f),h)
        return p
    design=freeze_design()
    weights=read(BUILD)
    verify(DESIGN,weights["design_sha256"])
    prior=read(BASE_COMMON_LOCK)
    for k in ("sources","reference_outputs"):
        for f,h in prior[k].items():
            verify(Path(f),h)
    if sum(x["documents"] for x in prior["datasets"].values())!=14256:
        raise ValueError("Original common cohort changed")
    for f in ("config.json","tokenizer.json"):
        verify(ART/f,weights[f.replace(".json","_sha256")])
    files=(Path(__file__),Path(common.__file__),BASE_COMMON_LOCK,DESIGN,BUILD,ART/"config.json",ART/"tokenizer.json",
           *(Path(f) for f in prior["sources"]))
    p={**{key:prior[key] for key in ("datasets","scorer","settings","gate","reference_outputs")},
       "sources":{str(f):sha(f) for f in files},"model_paths":{NAME:str(ART)},
       "frozen_files":{NAME:{f:{"path":str(ART/f),"sha256":sha(ART/f)} for f in ("config.json","tokenizer.json")}},
       "checkpoint_sha256":weights["weights_sha256"],"count":design["parameters"],
       "scope":"Original 14256 common-task gate, paired public base and Code3.1; exact same compact artifact as original formal."}
    UTILITY.mkdir(parents=True,exist_ok=True)
    write_json(UTILITY_LOCK,p)
    print("locked original 14256 common",sha(UTILITY_LOCK),flush=True)
    return p


@torch.inference_mode()
def preflight(device):
    p=freeze_formal()
    info=read(BUILD)
    verify(ART/"model.safetensors",info["weights_sha256"])
    torch.cuda.set_device(device)
    model=load_checkpoint(ART,device)
    if (sum(x.numel() for x in model.parameters())!=p["parameters"] or
            {x.dtype for x in model.parameters()}!={torch.bfloat16}):
        raise ValueError("Ordinary loader recovered an incorrect parameter inventory")
    if sum(isinstance(getattr(l.self_attn,f"{k}_proj"),CompactProjection)
           for l in model.model.layers for k in PROJECTION_CONFIGS)!=64:
        raise ValueError("Ordinary loader did not instantiate 64 compact projections")
    _,_,cases=official.prompt_batches(p["settings"],p["expected_ids"])
    with decoder_layer_rope():
        decoder=Decoder(model,batch=p["settings"]["batch"],context=p["settings"]["config"]["cache_length"])
        checks=[decoder.verify(x[1][:40]) for x in (cases[0],cases[450],cases[1000])]
    out={"formal_lock_sha256":sha(FORMAL_LOCK),"checkpoint_sha256":sha(BUILD),
         "native_parameters":sum(x.numel() for x in model.parameters()),"compact_projections":64,
         "cuda_graph_verified":decoder.graph is not None,"probe_top1":checks,
         "primary_original_preflight_passes":all(checks[0]["top1"]),
         "peak_allocated_gib":torch.cuda.max_memory_allocated(device)/2**30}
    write_json(PRE,out)
    print("normal compact native entry",out,flush=True)
    if not out["primary_original_preflight_passes"]:
        raise ValueError("The previously fixed original formal preflight failed on this physical checkpoint")


def run_formal(device):
    p=freeze_formal()
    verify(FORMAL_LOCK,read(PRE)["formal_lock_sha256"])
    verify(BUILD,read(PRE)["checkpoint_sha256"])
    if not read(PRE)["primary_original_preflight_passes"]:
        raise ValueError("Formal run requires the frozen native preflight")
    with patch.multiple(official, RUN=RAW/"formal", LOCK=FORMAL_LOCK, freeze=lambda:p),             patch.object(official.transfer,"ART",ART.parent):
        official.run(NAME,device)


def report_formal():
    p=freeze_formal()
    f=RAW/"formal"/f"{NAME}.json"
    native=read(f)
    verify(FORMAL_LOCK,native["protocol_sha256"])
    verify(BUILD,native["checkpoint_sha256"])
    if not all(native["verification"]["top1"]):
        raise ValueError("Formal native verification did not pass")
    parent=p["same_full_fused"]
    verify(Path(parent["path"]),parent["sha256"])
    sources={NAME:sha(f),"full_fused":parent["sha256"]}
    roles={NAME:native["rows"],"full_fused":read(Path(parent["path"]))["rows"]}
    for name,source in p["paired_teacher_sources"].items():
        path=Path(source["path"])
        verify(path,source["sha256"])
        sources[name]=sha(path)
        roles[name]=[json.loads(line) for line in path.read_text().splitlines()]
    order=[NAME,"full_fused","code31","math31"]
    pairs={name:{(r["task"],r["id"]):r for r in roles[name]} for name in order}
    wanted={(task,i) for task,ids in p["expected_ids"].items() for i in ids}
    if any(len(roles[name])!=1483 or pairs[name].keys()!=wanted for name in order):
        raise ValueError("Exact official case coverage changed")
    summary={}
    for mode in ("raw","true_eos"):
        tasks={t:np.asarray([[
            bool(row["correct"]) and (mode=="raw" or t!="gsm8k" or row["finish"]=="eos")
            for row in (pairs[r][t,i] for i in p["expected_ids"][t])
        ] for r in order],dtype=float) for t in TASKS}
        point,draw=bootstrap(tasks,*p["bootstrap"])
        result={}
        for k,values in point.items():
            draws=draw[k]
            result[k]={"vs_full_fused":paired(values[0]-values[1],draws[0]-draws[1]),
                       "vs_code31":paired(values[0]-values[2],draws[0]-draws[2]),
                       "vs_math31":paired(values[0]-values[3],draws[0]-draws[3]),
                       "vs_strongest_teacher":paired(values[0]-values[2:].max(),draws[0]-draws[2:].max(0))}
        summary[mode]={"counts":{t:dict(zip(order,map(int,d.sum(1)),strict=True)) for t,d in tasks.items()},
                       "paired":result}
    write_json(FORMAL/"scores.json",{"protocol_sha256":sha(FORMAL_LOCK),"same_full_fused":parent,
                                     "raw_sha256":sources,"seconds":native["seconds"],"scores":summary})
    print("sealed original specialty",summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("design","build","freeze-formal","freeze-utility","preflight",
                                         "formal","report-formal","utility","report-utility"))
    parser.add_argument("--device",default="cuda:4")
    parser.add_argument("--tasks",nargs="+",choices=common.TASKS,default=common.TASKS)
    args=parser.parse_args()
    if args.stage in ("utility","report-utility"):
        with patch.multiple(common,freeze=freeze_utility,REPORT=UTILITY,RESULT=RAW/"utility",LOCK=UTILITY_LOCK,ROLE=NAME):
            if args.stage=="utility":
                common.evaluate(args.tasks,args.device)
            else:
                common.report()
    elif args.stage in ("build","preflight","formal"):
        {"build":build,"preflight":preflight,"formal":run_formal}[args.stage](args.device)
    else:
        {"design":freeze_design,"freeze-formal":freeze_formal,"freeze-utility":freeze_utility,"report-formal":report_formal}[args.stage]()
