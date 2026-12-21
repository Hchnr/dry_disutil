"""Separate late Math-delta dose from trace-selected allocation under fixed reciprocal Q/K gains."""

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from scripts import eval_olmo31_donor_only as component
from scripts import olmo31_first_fork_state_patch as replay
from scripts import olmo31_reciprocal_rope_gains as phase
from scripts import olmo31_sequence_weight_balance as sequence
from scripts import recover_olmo31_reciprocal_math_reference as native
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

NAME = "olmo31_late_uniform_donor"
REPORT = phase.REPORT / "late_uniform_donor"
ART = phase.ART / "late_uniform_donor"
RAW = phase.RAW / "late_uniform_donor"
LOCK = REPORT / "protocol.json"
UNIFORM = ("uniform_donor", "uniform_reciprocal")
REFERENCE = {"trace_donor":"donor_only", "trace_reciprocal":"reciprocal", "code31":"code31", "math31":"math31"}
ROLES = ("trace_donor","trace_reciprocal",*UNIFORM,"code31","math31")
LATE = tuple(range(16,32))
TOLERANCE = .0025
read = phase.read


def pin():
    if LOCK.exists():
        p=read(LOCK)
        for f,d in p["sources"].items():
            verify(Path(f),d)
        return p
    reuse=phase.checked()
    baseline=read(phase.REPORT/"results.json")
    verify(phase.PLAN,baseline["protocol_sha256"])
    configuration=read(sequence.LOCK)
    provenance=read(component.RECEIPT)
    actual=read(sequence.candidate_manifest("balanced_fit"))
    fit=read(sequence.FIT)
    verify(component.LOCK,provenance["protocol_sha256"])
    verify(sequence.FIT,provenance["fit_sha256"])
    verify(sequence.LOCK,actual["protocol_sha256"])
    verify(sequence.FIT,actual["fit_sha256"])
    if provenance["path"]!=reuse["parent"] or provenance["weights_sha256"]!=reuse["parent_weights_sha256"]:
        raise ValueError("Original reciprocal parent does not have the expected trace-selected writeback")
    if [i for coefficient, group in zip(actual["deployment"]["theta"][4:],configuration["down_layers"],strict=True)
        if coefficient for i in range(group[0],group[1]+1)] != list(LATE):
        raise ValueError("Expected exactly late-block trace-selected physical support")
    gain=read(phase.REPORT/"construction.json")["physically_changed_weights"]["reciprocal"]
    verify(Path(gain["path"]),gain["sha256"])
    archived={}
    refs=(Path(__file__),phase.PLAN,phase.REPORT/"construction.json",phase.REPORT/"results.json",sequence.LOCK,
          sequence.FIT,sequence.candidate_manifest("balanced_fit"),sequence.candidate_manifest("same_dose_uniform"),
          component.LOCK,component.RECEIPT,Path(gain["path"]),Path(replay.__file__),Path(native.__file__),
          Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"),Path("src/drydistill/olmo_decode.py"),
          Path("src/drydistill/olmo_rope.py"))
    for role, old_role in REFERENCE.items():
        f=phase.RAW/f"{old_role}.json"
        verify(f,baseline["raw_hashes"][old_role])
        archived[role]={"path":str(f),"sha256":sha(f)}
    sources = refs + tuple(Path(x["path"]) for x in archived.values())
    checkpoint_proofs={}
    for name,folder in sequence.SOURCE.items():
        source=folder/"source.json"
        sources+= (source,folder/"config.json",folder/"tokenizer.json")
        checkpoint_proofs[name]={"path":str(folder),"metadata_sha256":sha(source),
            "weights":{r["path"]:r["lfs"]["oid"] for r in read(source)["entries"] if r["path"].endswith(".safetensors")}}
    p={"sources":{str(f):sha(f) for f in sources},"role_archives":archived,
       "teacher_sources":checkpoint_proofs,"trace_donor":provenance,"target_squared_dose":provenance["actual_donor_energy"],
       "locked_layers_one_based":[i+1 for i in LATE],"suppressed_columns_excluded":configuration["coordinates"],
       "previous_actual_block_coefficients":actual["deployment"]["theta"][4:],"reciprocal_gain_bundle":gain,
       "diagnostic":reuse["cohort"],"settings":reuse["settings"],"bootstrap":reuse["bootstrap"],
       "roles":ROLES,"parameters":reuse["parameters"],"dose_relative_tolerance":TOLERANCE,
       "inherited_fitting":{"retained_teacher_trajectories_per_replay":fit["unmasked_full_sequence_rows_per_replay"],
          "two_attempts_scored_input_positions":256392,"two_attempts_body_forwards":162,"construction_source":str(sequence.REPORT)},
       "scope":"Causal only, in previously generated 20 GSM and 12 execution prompts. Preserve the real trace-parent layer and column support "
               "but choose one scalar only from original BF16 squared weight displacement, never read trajectories or scores in finding it. "
               "The reciprocal gain bundle is copied byte-for-byte into each new checkpoint. No new calibration/gradient/generation for construction. "
               "The study reuses prior trace-selected support and dose, and is not a fresh evidence set or an official admission test.",
       "primary":"Original raw correct and true EOS in math, verified execution in code, mean of the two tasks. "
                 "Compare uniform vs trace matched separately with and without Q/K; report the difference of those paired differences."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,p)
    print("frozen causal dose/depth check",sha(LOCK),"target",p["target_squared_dose"],flush=True)
    return p


def audit_source(model):
    for f,d in model["weights"].items():
        verify(Path(model["path"])/f,d)


def receipt(role):
    return REPORT/f"{role}.json"


@torch.inference_mode()
def build(device):
    p=pin()
    code,math=p["teacher_sources"]["code31"],p["teacher_sources"]["math31"]
    for model in (code,math):
        audit_source(model)
    trace=Path(p["trace_donor"]["path"])
    verify(trace/"model.safetensors",p["trace_donor"]["weights_sha256"])
    base=read_weights(Path(code["path"]))
    math_source=Weights(Path(math["path"]))
    saved_gain=load_file(p["reciprocal_gain_bundle"]["path"])
    target=p["target_squared_dose"]
    tensor_pairs=[]
    true_layer_dose=[]
    masks=p["suppressed_columns_excluded"]
    with safe_open(trace/"model.safetensors",framework="pt",device="cpu") as archived:
        if any(not torch.equal(base[k],archived.get_tensor(k)) for k in saved_gain):
            raise ValueError("Trace and native Code parent gain tensors differ before reciprocal rule")
        for i,cols in enumerate(masks):
            key=sequence.MATRIX.format(i)
            a=base[key].to(device=device,dtype=torch.float32)
            physical=archived.get_tensor(key).to(device=device,dtype=torch.float32)-a
            energy=float(physical.square().sum(dtype=torch.float64))
            true_layer_dose.append(energy)
            if i not in LATE:
                if energy:
                    raise ValueError("Unexpected early-layer Math writeback")
                continue
            if bool(physical[:,cols].any()) or not energy:
                raise ValueError("Original donor support changed")
            donor=math_source.tensor(key,device).float()-a
            donor[:,cols]=0.
            tensor_pairs.append((key,a,donor))
    if abs(sum(true_layer_dose)-target)>1e-5:
        raise ValueError("Archived actual BF16 donor dose failed independent remeasurement")

    def doses(coefficient):
        return [float(((w+coefficient*x).bfloat16().float()-w).square().sum(dtype=torch.float64))
                for _,w,x in tensor_pairs]

    lo,hi=0.,.75
    for _ in range(21):
        mid=(lo+hi)/2
        per_layer=doses(mid)
        actual_energy=sum(per_layer)
        if abs(actual_energy-target)<=1e-5*target:
            break
        if actual_energy<target:
            lo=mid
        else:
            hi=mid
    candidates=[(mid,per_layer),(lo,doses(lo)),(hi,doses(hi))]
    coefficient,per_layer=min(candidates,key=lambda z:abs(sum(z[1])-target))
    actual_energy=sum(per_layer)
    if abs(actual_energy-target)>p["dose_relative_tolerance"]*target:
        raise ValueError(f"No one-scalar BF16 endpoint matched within tolerance: {actual_energy} vs {target}")
    output={k:(v+coefficient*d).bfloat16().cpu() for k,v,d in tensor_pairs}
    del tensor_pairs
    changed={k:int(torch.count_nonzero(base[k]!=v)) for k,v in output.items()}
    measured=[float((output[sequence.MATRIX.format(i)].float()-base[sequence.MATRIX.format(i)].float()).square().sum(dtype=torch.float64)) for i in LATE]
    if abs(sum(measured)-actual_energy)>1e-5:
        raise ValueError("Saved native uniform weights differ from estimated BF16 dose")
    base.update(output)
    if len(base)!=355 or sum(w.numel() for w in base.values())!=p["parameters"] or any(w.dtype!=torch.bfloat16 for w in base.values()):
        raise ValueError("Wrong native stock BF16 parameter inventory")
    dose={"coefficient":coefficient,"target":target,"actual":sum(measured),"relative_error":abs(sum(measured)/target-1.),
          "original_layer_energy_1_to_32":true_layer_dose,"uniform_layer_energy_17_to_32":measured,
          "changed_coefficients":sum(changed.values()),"new_fitting_positions":0,"new_construction_forwards":0,
          "new_backward_steps":0,"optimize_only_realized_weight_distance":True}
    write_json(REPORT/"dose.json",{"protocol_sha256":sha(LOCK),**dose})
    print("physical BF16 standalone dose",coefficient,sum(measured),target,flush=True)
    stock=Path(code["path"])
    for role in UNIFORM:
        started=monotonic()
        if role=="uniform_reciprocal":
            base.update(saved_gain)
        folder=ART/role
        native_hash=write_student(base,read(stock/"config.json"),stock,folder)
        copyfile(stock/"chat_template.jinja",folder/"chat_template.jinja")
        with safe_open(folder/"model.safetensors",framework="pt",device="cpu") as f:
            if len(f.keys())!=355 or any(not torch.equal(x,f.get_tensor(k)) for k,x in base.items()):
                raise ValueError("Real native file does not preserve intended tensor update")
        write_json(receipt(role),{"protocol_sha256":sha(LOCK),"dose_sha256":sha(REPORT/"dose.json"),"path":str(folder),
                    "weights_sha256":native_hash,"parameters":p["parameters"],
                    "reciprocal_gains_sha256":p["reciprocal_gain_bundle"]["sha256"] if role=="uniform_reciprocal" else None,
                    "tokenizer_sha256":sha(folder/"tokenizer.json"),"native_config_sha256":sha(folder/"config.json"),
                    "all_native_tensors_reloaded":355,"export_seconds":monotonic()-started})
        print("ready native checkpoint",role,native_hash,flush=True)


@torch.inference_mode()
def run(role,device):
    p=pin()
    info=read(receipt(role))
    verify(LOCK,info["protocol_sha256"])
    verify(REPORT/"dose.json",info["dose_sha256"])
    model_path=Path(info["path"])
    for name,key in (("model.safetensors","weights_sha256"),("config.json","native_config_sha256"),("tokenizer.json","tokenizer_sha256")):
        verify(model_path/name,info[key])
    output=RAW/f"{role}.json"
    if output.exists():
        verify(receipt(role),read(output)["physical_receipt_sha256"])
        return
    model=load_checkpoint(model_path,device)
    if sum(x.numel() for x in model.parameters())!=p["parameters"] or {x.dtype for x in model.parameters()}!={torch.bfloat16}:
        raise ValueError("Not an exact native naturally loaded full-parameter checkpoint")
    settings=p["settings"]
    tokenizer=Tokenizer.from_file(settings["tokenizer"])
    cases=p["diagnostic"]
    max_context=((max(len(x["ids"])+x["limit"] for x in cases)+63)//64)*64
    with olmo_layer_rope(model),decoder_layer_rope():
        dec=Decoder(model,batch=16,context=max_context)
        checks={x["row"]["id"]:native.initial_pair(model,dec,x) for x in cases}
        ready=[x for x in cases if checks[x["row"]["id"]]["passes"]]
        stalled=[x for x in cases if not checks[x["row"]["id"]]["passes"]]
        stops=settings["stops"]
        rows=replay.decode_batches(model,dec,tokenizer,ready,{},stops,role,{})
        rows.extend(native.plain(model,x,tokenizer,stops) for x in stalled)
    if len(rows)!=len(cases) or {r["id"] for r in rows}!={x["row"]["id"] for x in cases}:
        raise ValueError("Unexpected diagnostic cases")
    RAW.mkdir(parents=True,exist_ok=True)
    write_json(output,{"protocol_sha256":sha(LOCK),"physical_receipt_sha256":sha(receipt(role)),"rows":rows,
                      "native_cache_comparison":checks,"full_sdpa_fallback":[x["row"]["id"] for x in stalled]})
    print("saved real diagnostic",role,len(rows),flush=True)


def report():
    p=pin()
    grouped= {task:[r["row"]["id"] for r in p["diagnostic"] if r["row"]["task"]==task] for task in ("gsm_diag","mbpp_diag")}
    files, all_rows = {}, {}
    for role in ROLES:
        if role in UNIFORM:
            path=RAW/f"{role}.json"
            note=read(path)
            verify(LOCK,note["protocol_sha256"])
            verify(receipt(role),note["physical_receipt_sha256"])
        else:
            old=p["role_archives"][role]
            path=Path(old["path"])
            verify(path,old["sha256"])
            note=read(path)
        rs=note["rows"]
        if len(rs)!=32 or {r["id"] for r in rs}!={i for ids in grouped.values() for i in ids}:
            raise ValueError("The real compared cohort and role ordering differ")
        all_rows[role]={r["id"]:r for r in rs}
        files[role]=sha(path)
    scores={}
    for mode in ("raw","raw_eos","explicit_eos"):
        def value(row):
            if row["task"]=="mbpp_diag":
                return row["strict"]
            if mode=="raw":
                return row["raw"]
            if mode=="raw_eos":
                return row["raw"] and row["finish"]=="eos"
            return row["strict"]
        data={task:np.asarray([[value(all_rows[r][i]) for i in ids] for r in ROLES]) for task,ids in grouped.items()}
        pnt,draw=bootstrap(data,*p["bootstrap"])
        parts={}
        for task,est in pnt.items():
            d=draw[task]
            parts[task]={"uniform_parent_minus_trace":paired(est[2]-est[0],d[2]-d[0]),
                         "uniform_reciprocal_minus_trace_reciprocal":paired(est[3]-est[1],d[3]-d[1]),
                         "reciprocal_in_uniform":paired(est[3]-est[2],d[3]-d[2]),
                         "reciprocal_in_trace":paired(est[1]-est[0],d[1]-d[0]),
                         "interaction_uniform_minus_trace":paired((est[3]-est[2])-(est[1]-est[0]),(d[3]-d[2])-(d[1]-d[0])),
                         "uniform_reciprocal_minus_strongest_teacher":paired(est[3]-est[4:].max(),d[3]-d[4:].max(0))}
        scores[mode]={"counts":{t:dict(zip(ROLES,map(int,v.sum(1)),strict=True)) for t,v in data.items()},"paired":parts}
    write_json(REPORT/"scores.json",{"protocol_sha256":sha(LOCK),"dose_sha256":sha(REPORT/"dose.json"),
                                     "candidate_receipts":{r:sha(receipt(r)) for r in UNIFORM},"raw_sha256":files,
                                     "scores":scores})
    print("paired causal diagnostics",scores,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","build","run","report"))
    cli.add_argument("--device",default="cuda:4")
    cli.add_argument("--role",choices=UNIFORM)
    args=cli.parse_args()
    if args.stage=="run":
        run(args.role,args.device)
    elif args.stage=="build":
        build(args.device)
    else:
        {"freeze":pin,"report":report}[args.stage]()
