"""Fold the late B context-response difference into the fixed native O weight."""

import argparse
from contextlib import ExitStack
from hashlib import sha256 as digest
import gzip
from urllib.parse import urlsplit
import json
from pathlib import Path
import shutil
from unittest.mock import patch

from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F

import audit_qwen15b_bundle35_two_swap as two
import score_qwen15b_attention_interaction_guard as rejected
from drydistill.eval_data import sha256
from drydistill.eval_run import save


EX,OLD,SOURCE,VALUES,READOUT,DEV=two.ex,two.ex.OLD,two.ex.SOURCE,two.ex.VALUES,two.ex.READOUT,two.ex.DEV
REPORT=EX.REPORT.with_name("qwen15b_rank128_bundle35_conditional_late_o")
WORK=EX.WORK.with_name(REPORT.name)
OUT,STRICT=REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM="rank128_bundle35_conditional_lateO"
TARGET=WORK/ARM
LATE,RIDGE,CAP=13,.10,.02
read=EX.read


def fresh_c4_reservoir():
    hosts,texts=set(),set()
    def collect(node):
        if isinstance(node,dict):
            if isinstance(node.get("host"),str):
                hosts.add(node["host"].casefold().removeprefix("www."))
            if isinstance(node.get("text_sha256"),str):
                texts.add(node["text_sha256"])
            for value in node.values():
                collect(value)
        elif isinstance(node,list):
            for value in node:
                collect(value)
    protocol_sources=sorted(EX.REPORT.parent.glob("qwen15b_*/**/protocol.json"))
    for file in protocol_sources:
        collect(read(file))
    raw=(Path("/tmp/dry_disutil_20261218/qwen15b_anchor_ffn/c4_validation_shard04.gz"),
         Path("/tmp/dry_disutil_20261218/qwen15b_fold_ffn/c4_validation_shard05.gz"))
    paths=[]
    used_reservoir_hosts=set(hosts)
    for part,path in zip((4,5),raw,strict=True):
        candidates=[]
        with gzip.open(path,"rt",encoding="utf8") as stream:
            for j,line in enumerate(stream):
                r=json.loads(line)
                h=(urlsplit(r["url"]).hostname or "").casefold().removeprefix("www.")
                if not h or h in hosts or len(r["text"])<1600:
                    continue
                full=digest(r["text"].encode()).hexdigest()
                if full in texts:
                    continue
                k=digest(f"conditional-lateO-C4-official-shard/{part}/{j}".encode()).digest()
                candidates.append((k,j,h,full,r["text"][:8192]))
        picked=[]
        for _,j,h,full,text in sorted(candidates):
            if h in used_reservoir_hosts:
                continue
            used_reservoir_hosts.add(h)
            picked.append({"id":f"c4-conditional-lateO-{part:02}-{j:06}","host":h,"full_text_sha256":full,
                           "source_row":j,"text":text})
            if len(picked)==96:
                break
        if len(picked)!=96:
            raise ValueError("Insufficient independent official C4 hosts for deterministic prospective reservoir")
        dest=WORK/f"fresh_c4_validation_{part:02}_reservoir.jsonl"
        content="".join(json.dumps(x,ensure_ascii=False)+"\n" for x in picked)
        if dest.exists() and dest.read_text()!=content:
            raise ValueError("Prospective full-host C4 reservoir changed")
        if not dest.exists():
            dest.write_text(content)
        paths.append(dest)
    return paths,raw,protocol_sources


def freeze():
    origin=read(EX.REPORT/"plan.json")
    source=read(EX.REPORT/"construction.json")
    fixed=read(EX.REPORT/"fit_schedule.json")
    static=two.unpack(read(EX.REPORT/"static_rank_transfer.json")["static_allocation"])
    current=two.unpack(fixed["frozen_real_allocation"])
    common=static&current
    off,on=sorted(static-current),sorted(current-static)
    if (len(common)!=33 or off!=[(1,0,25),(1,0,32)] or on!=[(11,0,4),(13,1,7)]
            or source["parameters"]!=origin["parameters"]):
        raise ValueError("The exact existing conditional mechanism anchor changed")
    _,registered,_,_=OLD.previous.DEPTH.prior.calibration.inputs()
    scopes=((VALUES.REPORT/"plan.json","data"),(SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
            (SOURCE.history.qp.REPORT/"plan.json","samples"),(SOURCE.history.REPORT/"plan.json","samples"),
            (SOURCE.REPORT/"plan.json","data"),(OLD.PRIOR.REPORT/"plan.json","samples"),
            (OLD.previous.BASE.REPORT/"plan.json","data"),(OLD.EXCHANGE.BASE_FOLD.REPORT/"plan.json","data"),
            (EX.TAIL.REPORT/"plan.json","data"),(OLD.EXCHANGE.REPORT/"plan.json","data"),
            (OLD.previous.REPORT/"plan.json","data"),(OLD.REPORT/"plan.json","data"),(EX.prior.REPORT/"plan.json","data"),
            (EX.REPORT/"plan.json","data"),(rejected.REPORT/"plan.json","data"))
    ids,prefixes,windows=set(),set(),set()
    for f,k in scopes:
        for groups in read(f)[k].values():
            for rows in groups.values():
                for x in rows:
                    if "id" in x:
                        ids.add(x["id"])
                        prefixes.add(x["normalized_prefix_sha256"])
                    windows.update(VALUES.shingles(x["input_ids"]))
    for group in registered.values():
        for seqs in group.values():
            for x in seqs:
                windows.update(VALUES.shingles(x))
    natural=OLD.EXCHANGE.REPORT/"fresh_capacity_screen/protocol.json"
    with (patch.object(SOURCE.fresh.S.scorer,"OUT",natural.parent),
          patch.object(SOURCE.fresh.S.replay,"save",lambda *_args,**_kwargs:None)):
        _,seen,_=SOURCE.fresh.S.replay.prepare_replay()
    for docs in seen.values():
        for identity,tokens in docs:
            ids.add(identity)
            windows.update(VALUES.shingles(tokens))
    for identity,tokens in SOURCE.history.old_natural_inputs():
        ids.add(identity)
        windows.update(VALUES.shingles(tokens))
    tok=Tokenizer.from_file(str(Path(source["path"])/"tokenizer.json"))
    c4_paths,c4_raw,c4_sources=fresh_c4_reservoir()
    paths_by_domain={**VALUES.SOURCES,"web":c4_paths}
    used_selected_hosts=set()
    data={}
    for role,length in (("fit",128),("mechanism_probe",96),("blind_probe",256)):
        data[role]={d:[] for d in OLD.PRIOR.DOMAINS}
        for d,paths in paths_by_domain.items():
            n=(4 if d in ("web","en") else 2) if role=="fit" else (1 if role=="mechanism_probe" else (12 if d=="web" else 2))
            for j,path in enumerate((*paths,paths[0])):
                more=n if j<len(paths) else len(paths)*n-len(data[role][d])
                if not more:
                    continue
                salt=f"qwen-lateB-conditionalO-v1/{role}/{d}/{path}/"
                rows=[json.loads(x) for x in path.read_text().splitlines()]
                selected=0
                for x in sorted(rows,key=lambda r:digest((salt+r["id"]).encode()).digest()):
                    prefix=digest(VALUES.text_key(x["text"]).encode()).hexdigest()
                    if x["id"] in ids or prefix in prefixes or x.get("host") in used_selected_hosts:
                        continue
                    tokens=tok.encode(x["text"],add_special_tokens=False).ids[:length]
                    sh=VALUES.shingles(tokens)
                    if len(tokens)!=length or sh & windows:
                        continue
                    data[role][d].append({"id":x["id"],"path":str(path),"normalized_prefix_sha256":prefix,"input_ids":tokens,
                                         "source_text_sha256":digest(x["text"].encode()).hexdigest(),
                                         **({"host":x["host"],"full_text_sha256":x["full_text_sha256"]} if "host" in x else {})})
                    ids.add(x["id"])
                    prefixes.add(prefix)
                    windows.update(sh)
                    if "host" in x:
                        used_selected_hosts.add(x["host"])
                    selected+=1
                    if selected==more:
                        break
                if selected!=more and (d=="web" or j==len(paths)):
                    raise ValueError(f"Not enough unused {role}/{d} independent windows")
    cols=(Path(__file__),Path(EX.__file__),Path(two.__file__),Path(EX.prior.__file__),Path(READOUT.__file__),
          EX.REPORT/"fit_schedule.json",EX.REPORT/"static_rank_transfer.json",EX.REPORT/"construction.json",natural,
          EX.REPORT/"frozen_late_b_branch_diagnostic/protocol.json",
          *c4_paths,*c4_raw,*c4_sources,*(f for f,_ in scopes),*(p for paths in VALUES.SOURCES.values() for p in paths))
    rule={"source_sha256":{str(x):sha256(x) for x in cols},"start":source,"parent_3p1762":origin["start"],
          "teacher":origin["teacher"],"teacher_parameters":origin["teacher_parameters"],"parameters":source["parameters"],
          "first_restored_axes":off,"second_removed_axes":on,"common_33_bundles":sorted(common),
          "data":data,"existing_shape_physical_O_layer_one_based":LATE+1,"added_runtime_parameters":0,
          "C4_provenance":"Two official local C4 validation shards 04/05, fixed host-disjoint reservoirs; old Qwen protocol hosts and text digests excluded in addition to the document/window registry.",
          "new_calibration_inputs":4608,"unopened_mechanism_inputs":1344,"new_blind_inputs":12288,
          "method":"Keep the exact AB compact Q/K/V/O, vocabulary and all FFN structure. No new runtime operator. "
                   "At B's late attention (layer14), hold B-early restore present. On each of 36 independent training "
                   "docs compute the actual native BF16 late-B output increment at both h0 (A absent) and hA "
                   "(A present). Conditional target is delta_B(h0)-delta_B(hA). Local-only same-size control targets "
                   "-delta_B(hA). Regress either on the retained pre-O features of the native AB forward. Equal domain, "
                   "equal docs within domain and normalize each document by baseline AB output energy. "
                   "Use standardized full covariance closed-form ridge 0.1 and clip each O column update to 2% "
                   "before single BF16 round. Write each one in-place into its original physical tensor. No tuning, "
                   "checkpoint/source shape selection, or label use. New unlabeled 14-doc mechanism panel mandatory for "
                   "reporting generalization but never adjusts a coefficient.",
          "holdout_controls":"Exact 3.1762 qualified parent as an arm; archived same physical 35 startup masks 00, "
                              "10, 01 and 11 fully replayed; same-size local-only W_O repair and conditional W_O primary. "
                              "Compare each to same original 3.109 reference. Only conditional eligible to move.",
          "intact_gates":"Unseen 48 docs (24 C4 + six other domains) and original fixed PROBE require seventh domains "
                         "and macro NLL under .005/.002, each complete vocab KL <=.003. Then original natural/800/utility."}
    lock=REPORT/"plan.json"
    if lock.exists():
        if read(lock)!=rule:
            raise ValueError("Frozen conditional O weight repair protocol changed")
    else:
        save(lock,rule)
    return rule,registered


def roles(plan):
    fixed={tuple(x) for x in plan["common_33_bundles"]}
    a,b=map(tuple,plan["first_restored_axes"])
    aa,bb=map(tuple,plan["second_removed_axes"])
    return {"00_static":fixed|{a,b},"10_layer12":fixed|{aa,b},"01_layer14":fixed|{a,bb},
            "11_original":fixed|{aa,bb},"B_absent_A0":fixed|{a},"B_absent_A1":fixed|{aa}}


def install(net,base,spec):
    layout={}
    for i,g,k in sorted(spec):
        layout.setdefault(i,[]).append((g,k))
    for i in range(1,28):
        EX.prior.set_layer(net,base,i,layout.get(i,[]),True)


class Captured(Exception):
    pass


@torch.inference_mode()
def capture(net, sequences):
    found={}
    a=net.model.layers[LATE].self_attn
    current=None
    raw={}
    def before(module,args):
        z=args[0]
        if hasattr(module,"keep"):
            z=z.index_select(-1,module.keep)
        raw["z"]=z[0].detach()
    def finish(_layer,_args,output):
        found[current]=(raw.pop("z"),output[0][0].detach())
        raise Captured()
    with a.o_proj.register_forward_pre_hook(before),a.register_forward_hook(finish):
        for current,ids in sequences.items():
            try:
                net.model(input_ids=torch.tensor(ids,device=DEV)[None],use_cache=False)
            except Captured:
                continue
            raise ValueError("Fixed repair's native O layer was not reached")
    return found


def collection(net,base,masks,inputs):
    live={}
    for key in ("01_layer14","11_original","B_absent_A0","B_absent_A1"):
        install(net,base,masks[key])
        live[key]=capture(net,inputs)
    return live


def targets(rows):
    for key,(x,y) in rows["11_original"].items():
        d0=rows["01_layer14"][key][1].float()-rows["B_absent_A0"][key][1].float()
        da=y.float()-rows["B_absent_A1"][key][1].float()
        yield key,x,y,d0-da,-da


@torch.inference_mode()
def fit(reference,live):
    n={}
    for domain,_ in live["11_original"]:
        n[domain]=n.get(domain,0)+1
    actual,desired=[],[]
    for key,X,Y,conditional,local in targets(live):
        root=(Y.float().square().sum()*n[key[0]]).clamp_min(1e-20).sqrt()
        actual.append(X.float()/root)
        desired.append(torch.cat((conditional,local),dim=1)/root)
    A=torch.cat(actual)
    T=torch.cat(desired)
    scale=A.square().sum(0).clamp_min(1e-20).sqrt()
    z=A/scale
    gram=z.T@z
    gram=(gram+gram.T)*.5
    gram.diagonal().add_(RIDGE)
    tri=torch.linalg.cholesky(gram)
    step=(torch.cholesky_solve(z.T@T,tri)/scale[:,None]).T
    out=[]
    for change in step.split(reference.shape[0]):
        dose=(CAP*reference.float().norm(dim=0)/change.norm(dim=0).clamp_min(1e-20)).clamp_max(1.)
        weight=(reference.float()+change*dose).bfloat16()
        if not weight.isfinite().all() or weight.shape!=reference.shape:
            raise ValueError("Invalid native fitted physical O layout")
        ratio=(weight.float()-reference.float()).norm(dim=0)/reference.float().norm(dim=0).clamp_min(1e-20)
        out.append((weight,{"fraction_clipped_O_columns":float((dose<1).float().mean()),
                            "actual_BF16_O_relative_L2":float((weight.float()-reference.float()).norm()/reference.float().norm()),
                            "actual_O_col_relative_L2_max":float(ratio.max()),
                            "actual_O_BF16_parameters_changed":int((weight!=reference).sum())}))
    return out,{"training_positions":len(A),"retained_features":A.shape[1],"chol_min_sq":float(tri.diagonal().square().min()),
                "chol_max_sq":float(tri.diagonal().square().max())}


@torch.inference_mode()
def mechanism(rows,main,local):
    stats={}
    for (d,j),X,Y,condition,plain in targets(rows):
        if (X.dtype,Y.dtype)!=(torch.bfloat16,torch.bfloat16):
            raise ValueError("Use actual BF16 captured O input and output")
        e=Y.float().square().sum().clamp_min(1e-20)
        u=F.linear(X,main).float()-Y.float()
        v=F.linear(X,local).float()-Y.float()
        stats[f"{d}:{j}"]={"conditional_target_energy":float(condition.square().sum()/e),
            "local_target_energy":float(plain.square().sum()/e),
            "conditional_residual_after_conditional":float((condition-u).square().sum()/e),
            "conditional_residual_after_local":float((condition-v).square().sum()/e),
            "local_residual_after_local":float((plain-v).square().sum()/e),
            "local_residual_after_conditional":float((plain-u).square().sum()/e)}
    return stats


def export(plan,weight):
    base=Path(plan["start"]["path"])
    TARGET.mkdir(exist_ok=True)
    state=load_file(base/"model.safetensors")
    key=f"model.layers.{LATE}.self_attn.o_proj.weight"
    if state[key].shape!=weight.shape or state[key].dtype!=weight.dtype:
        raise ValueError("Attempted to change physical O capacity")
    state[key]=weight.detach().cpu().contiguous()
    for file in (*OLD.previous.DEPTH.prior.ASSETS,"vocabulary.safetensors","qk_shape_runtime.json"):
        shutil.copyfile(base/file,TARGET/file)
    shutil.copyfile(base/"config.json",TARGET/"config.json")
    shutil.copyfile(base/"mapping.json",TARGET/"mapping.json")
    stage=TARGET/"model.pending"
    save_file(state,stage,metadata={"format":"pt"})
    stage.replace(TARGET/"model.safetensors")
    check=load_file(TARGET/"model.safetensors")
    if not all(v.view(torch.int16).equal(check[k].view(torch.int16)) for k,v in state.items()):
        raise ValueError("BF16 checkpoint readback changed due to export")
    files={name:sha256(TARGET/name) for name in (*OLD.previous.DEPTH.prior.FILES,"vocabulary.safetensors")}
    if any(files[k]!=plan["start"]["files"][k] for k in files if k!="model.safetensors"):
        raise ValueError("The weight-only correction changed immutable configuration or vocabulary")
    save(TARGET/SOURCE.MANIFEST,{**read(SOURCE.RELEASE),"tensor_and_mapping_sha256":files,"parameters":plan["parameters"]})
    save(REPORT/"construction.json",{**plan["start"],"path":str(TARGET),"files":files,
         "plan_sha256":sha256(REPORT/"plan.json"),"exact_shape_runtime_sha256":sha256(TARGET/"qk_shape_runtime.json"),
         "input_complement_manifest_sha256":sha256(TARGET/SOURCE.MANIFEST),"only_changed_tensor":key,
         "native_BF16_tensors_reread_exact":len(check),"physical_parameters_added":0})


def native(device):
    item=read(REPORT/"construction.json")
    root=Path(item["path"])
    if sha256(root/"qk_shape_runtime.json")!=item["exact_shape_runtime_sha256"]:
        raise ValueError("Frozen AB runtime configuration changed unexpectedly")
    with patch.object(OLD.value_loader,"install_modules",EX.prior.structure):
        return OLD.value_loader.load_qwen_rank128_compact_value(root,device,SOURCE.STATE)


def run(plan,registered):
    masks=roles(plan)
    parent=OLD.value_loader.load_qwen_rank128_compact_value(plan["parent_3p1762"]["path"],DEV,SOURCE.STATE)
    work=OLD.value_loader.load_qwen_rank128_compact_value(plan["parent_3p1762"]["path"],DEV,SOURCE.STATE)
    qk={i:(v.self_attn.q_proj,v.self_attn.k_proj) for i,v in enumerate(work.model.layers)}
    raw_weight=work.model.layers[LATE].self_attn.o_proj.weight.detach()
    fit_rows=collection(work,qk,masks,VALUES.sequence_inputs(plan["data"]["fit"]))
    ((main,main_fit),(local,local_fit)),status=fit(raw_weight,fit_rows)
    fit_replay=mechanism(fit_rows,main,local)
    del fit_rows
    probe=collection(work,qk,masks,VALUES.sequence_inputs(plan["data"]["mechanism_probe"]))
    held_replay=mechanism(probe,main,local)
    del probe
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"local":local_fit,"conditional":main_fit,
         "regression":status,"fit_actual_BF16_projection_replay":fit_replay,
         "unlabeled_independent_mechanism_probe":held_replay,"no_fit_or_reselection_from_probe":True})
    save_file({"o_proj.weight":local.detach().cpu().contiguous()},REPORT/"local_same_capacity_control.safetensors")
    export(plan,main)
    candidate=native(DEV)
    local_disk=load_file(REPORT/"local_same_capacity_control.safetensors",device=DEV)["o_proj.weight"]
    if not torch.equal(local.view(torch.int16),local_disk.view(torch.int16)):
        raise ValueError("Matched local O physical replacement changed after disk load")
    install(work,qk,masks["11_original"])
    work.model.layers[LATE].self_attn.o_proj.weight=nn.Parameter(main,requires_grad=False)
    x=torch.tensor([r["input_ids"] for r in plan["data"]["fit"]["web"][:2]],device=DEV)
    with torch.inference_mode():
        a=work(input_ids=x,use_cache=True)
        b=candidate(input_ids=x,use_cache=True)
        ids=candidate.generate(input_ids=x[:1,:64],attention_mask=torch.ones_like(x[:1,:64]),do_sample=False,max_new_tokens=8)
    same=torch.equal(a.logits.view(torch.int16),b.logits.view(torch.int16))
    kv=all(torch.equal(v.view(torch.int16),t.view(torch.int16)) for p,q in zip(a.past_key_values.layers,b.past_key_values.layers,strict=True)
           for v,t in ((p.keys,q.keys),(p.values,q.values)))
    if not same or not kv or ids.shape!=(1,72):
        raise ValueError("Native weight repair checkpoint failed exact load and forward")
    save(REPORT/"generation_probe.json",{"B2_T128_original_vocab_logits_bitwise":same,"all_KV_bitwise":kv,
         "shape":list(b.logits.shape),"greedy_tail":ids[0,-8:].tolist(),"construction_sha256":sha256(REPORT/"construction.json")})
    del a,b
    referee=OLD.EXCHANGE.QUALIFIED.native(DEV)
    order=("qualified_3p1762","00_static","10_layer12","01_layer14","11_original","local_O_same_capacity","conditional_O_same_capacity")
    panels=(("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
            ("original_probe",{(d,j+1):v for d,g in registered.items() for j,v in enumerate(g["probe"])}))
    output={}
    for tag,seq in panels:
        anchor=READOUT.run_reference(referee,seq,DEV)
        scores,sizes={},{}
        for name in order:
            if name=="qualified_3p1762":
                active=parent
                count=plan["parent_3p1762"]["parameters"]
            elif name=="conditional_O_same_capacity":
                active=candidate
                count=plan["parameters"]
            else:
                active=work
                count=plan["parameters"]
                install(work,qk,masks[name] if name in masks else masks["11_original"])
                w=local_disk if name=="local_O_same_capacity" else raw_weight
                work.model.layers[LATE].self_attn.o_proj.weight=nn.Parameter(w,requires_grad=False)
            if sum(p.numel() for p in active.parameters())!=count:
                raise ValueError("A matched physical O-control count changed")
            scores[name]=READOUT.measure(active,name,DEV,seq,anchor)
            sizes[name]=count
        del anchor
        stat=VALUES.by_domain(seq,scores)
        gates={name:VALUES.verdict({d:{"constrained":x[name]} for d,x in stat.items()}) for name in order}
        f=REPORT/f"{tag}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(f,[x for v in scores.values() for x in v])
        output[tag]={"native_probe_each_domain":stat,"gates":gates,"physical_counts":sizes,"raw_sha256":sha256(f)}
        print("Physical O-only context repair",tag,gates,flush=True)
    passed=all(v["gates"]["conditional_O_same_capacity"]["passed"] for v in output.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],"native_probes":output,
         "fit_schedule_sha256":sha256(REPORT/"fit_schedule.json"),"admitted_for_export":passed,
         "admitted_for_natural_qualification":passed})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","export","fresh","run","utility"))
    a=p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if a.action in ("freeze","export"):
        settings=freeze()
        if a.action=="export" and not (REPORT/"static_rank_transfer.json").exists():
            run(*settings)
    else:
        with patch.multiple(SOURCE,REPORT=REPORT,WORK=WORK,OUT=OUT,STRICT=STRICT,ARM=ARM,native=native):
            SOURCE.continue_gate(a.action)
