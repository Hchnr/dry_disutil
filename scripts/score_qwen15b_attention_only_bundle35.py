"""Physically cut 35 exact-shape shared RoPE bundles and leave all FFN intact."""

import argparse
from collections import defaultdict
from hashlib import sha256 as digest
import json
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

import score_qwen15b_bundled_rope_majority_exchange as prior
from drydistill.eval_data import sha256
from drydistill.eval_run import save


OLD,SOURCE,VALUES,READOUT,DEV = prior.old,prior.SOURCE,prior.VALUES,prior.READOUT,prior.DEV
TAIL = OLD.previous.tail
REPORT = prior.REPORT.with_name("qwen15b_rank128_attention_only_bundle35")
WORK = prior.WORK.with_name(REPORT.name)
OUT,STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM = "rank128_value48_ffn112_bundle35"
TARGET = WORK/ARM
BUNDLES,TRIALS,CAP = 35,4,2
DELTA = BUNDLES*(1+OLD.REPEATS)*2*OLD.WIDTH
read = prior.read


def freeze():
    parent = read(OLD.EXCHANGE.REPORT/"construction.json")
    approved = read(OLD.EXCHANGE.REPORT/"qualification_receipt.json")
    earlier = read(prior.REPORT/"plan.json")
    _,registered,_,counts = OLD.previous.DEPTH.prior.calibration.inputs()
    if approved["qualification"]!="pass" or parent["parameters"]!=approved["parameters"] or counts["fit"]!=3584:
        raise ValueError("The exact approved FFN parent or frozen original FIT changed")
    geometry = earlier["source_K_fit_1344"]
    measure = earlier["separate_registered_joint_FIT_3584"]
    active_fits = {d:[*geometry[d],*measure[d]] for d in geometry}
    scopes = ((VALUES.REPORT/"plan.json","data"),(SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
              (SOURCE.history.qp.REPORT/"plan.json","samples"),(SOURCE.history.REPORT/"plan.json","samples"),
              (SOURCE.REPORT/"plan.json","data"),(OLD.PRIOR.REPORT/"plan.json","samples"),
              (OLD.previous.BASE.REPORT/"plan.json","data"),(OLD.EXCHANGE.BASE_FOLD.REPORT/"plan.json","data"),
              (TAIL.REPORT/"plan.json","data"),(OLD.EXCHANGE.REPORT/"plan.json","data"),
              (OLD.previous.REPORT/"plan.json","data"),(OLD.REPORT/"plan.json","data"),(prior.REPORT/"plan.json","data"))
    ids,prefixes,windows = set(),set(),set()
    for path,key in scopes:
        for groups in read(path)[key].values():
            for samples in groups.values():
                for x in samples:
                    if "id" in x:
                        ids.add(x["id"])
                        prefixes.add(x["normalized_prefix_sha256"])
                    windows.update(VALUES.shingles(x["input_ids"]))
    for groups in registered.values():
        for samples in groups.values():
            for x in samples:
                windows.update(VALUES.shingles(x))
    natural = OLD.EXCHANGE.REPORT/"fresh_capacity_screen/protocol.json"
    with (patch.object(SOURCE.fresh.S.scorer,"OUT",natural.parent),
          patch.object(SOURCE.fresh.S.replay,"save",lambda *_args,**_kwargs:None)):
        _,history,_ = SOURCE.fresh.S.replay.prepare_replay()
    for samples in history.values():
        for key,x in samples:
            ids.add(key)
            windows.update(VALUES.shingles(x))
    for k,x in SOURCE.history.old_natural_inputs():
        ids.add(k)
        windows.update(VALUES.shingles(x))
    tok = Tokenizer.from_file(str(Path(parent["path"])/"tokenizer.json"))
    fresh = {d:[] for d in OLD.PRIOR.DOMAINS}
    for d,paths in VALUES.SOURCES.items():
        per = 12 if d=="web" else 2
        for j,path in enumerate((*paths,paths[0])):
            quota = per if j<len(paths) else len(paths)*per-len(fresh[d])
            if not quota:
                continue
            salt = f"qwen35-bundled-keep-ffn-v1/{d}/{path}/"
            samples = [json.loads(l) for l in path.read_text().splitlines()]
            n = 0
            for x in sorted(samples,key=lambda r:digest((salt+r["id"]).encode()).digest()):
                prefix = digest(VALUES.text_key(x["text"]).encode()).hexdigest()
                if x["id"] in ids or prefix in prefixes:
                    continue
                tokens = tok.encode(x["text"],add_special_tokens=False).ids[:256]
                sh = VALUES.shingles(tokens)
                if len(tokens)!=256 or sh & windows:
                    continue
                fresh[d].append({"id":x["id"],"path":str(path),"input_ids":tokens,"normalized_prefix_sha256":prefix,
                                 "source_text_sha256":digest(x["text"].encode()).hexdigest()})
                ids.add(x["id"])
                prefixes.add(prefix)
                windows.update(sh)
                n+=1
                if n==quota:
                    break
            if n!=quota and (d=="web" or j==len(paths)):
                raise ValueError(f"Exhausted disjoint {d} texts at {path}")
    paths = (Path(__file__),Path(prior.__file__),Path(OLD.__file__),Path(TAIL.__file__),Path(READOUT.__file__),natural,
             OLD.EXCHANGE.REPORT/"construction.json",OLD.EXCHANGE.REPORT/"qualification_receipt.json",
             prior.REPORT/"construction.json",*(p for p,_ in scopes),*(p for x in VALUES.SOURCES.values() for p in x))
    rule = {"start":parent,"parameters":parent["parameters"]-DELTA,"teacher":earlier["teacher"],
            "teacher_parameters":earlier["teacher_parameters"],"added_physical_parameters_removed":DELTA,
            "old_same_layout_near_budget":read(prior.REPORT/"construction.json"),
            "source_sha256":{str(x):sha256(x) for x in paths},"data":{"fit":active_fits,"blind_probe":fresh},
            "geometry_FIT_1344":geometry,"causal_joint_FIT_3584":measure,
            "no_new_fit_texts":True,"bundle_count":BUNDLES,"maximum_per_layer":CAP,
            "construction":"No physical or numerical change to any FFN, tokenizer, vocabulary, V/O or first block "
                           "projection. Recompute 8 candidates per group by K times shared Q weight energy, followed "
                           "by real BF16 Q/K/V capture and exact causal attention change propagated through current O. "
                           "Jointly choose 35 shared K plus all 6 corresponding Q RoPE bundle cuts; at most 2 per layer, "
                           "layer1 excluded. For each step physically materialize each of the four lowest remaining "
                           "eligible distinct-layer candidates, run real full vocab and native original-shape Q/K, "
                           "and keep the one minimizing the committed causal objective. 1344 existing geometry "
                           "positions, distinct 3584 registered label-bearing FIT positions for model decisions.",
            "robust_score":"Lexicographically minimize the amount of worst-domain parent-referenced true NLL beyond "
                           "+.002 and macro beyond +.001, then .30*worst C4 document KL to parent + .30*worst non-C4 "
                           "document KL to parent + .25*mean document KL to parent + .15*positive worst-document "
                           "KL increase vs original 3.109 reference. All measured end to end on training-only text.",
            "control":"Compare exact 3.1762 qualified parent, 30/20 exact original-shape prior, and same physical "
                      "35-bundle locally-ranked static arm, all measured on original agreement IDs. New shape "
                      "still keeps zero rows transient only; checked Q/K loader reads actual fewer BF16 rows.",
            "gates":"The single frozen real artifact on new 24 C4 + six domains 24 docs and old fixed probe each needs "
                    "all original domain .005/macro .002 true label NLL and per-domain full-vocab KL .003 against "
                    "original 3.109. Then preserve unaltered 256 next gate, 800 complete-teacher and official utility."}
    lock=REPORT/"plan.json"
    if lock.exists():
        if read(lock)!=rule:
            raise ValueError("Frozen all-attention physical plan changed")
    else:
        save(lock,rule)
    return rule,registered


def native(device):
    item=read(REPORT/"construction.json")
    runtime=Path(item["path"])/"qk_shape_runtime.json"
    if sha256(runtime)!=item["exact_shape_runtime_sha256"]:
        raise ValueError("Original-shape runtime metadata mutated")
    with patch.object(OLD.value_loader,"install_modules",prior.structure):
        return OLD.value_loader.load_qwen_rank128_compact_value(item["path"],device,SOURCE.STATE)


@torch.inference_mode()
def true_losses(model,left,right):
    docs=[]
    for (keys,X,past),(other,_,qualified) in zip(left,right,strict=True):
        if keys!=other:
            raise ValueError("Paired calibration rows differ")
        pkl,okl,nll=[],[],[]
        for now,(a,pa,y,loss),(b,pb,_,_) in zip(TAIL.read_chunks(model,X),past,qualified,strict=True):
            pkl.append((pa*(a-now)).sum(-1,dtype=torch.float64))
            okl.append((pb*(b-now)).sum(-1,dtype=torch.float64))
            nll.append((-now.gather(-1,y)).flatten()-loss)
        scalars=[torch.cat(v).reshape(len(keys),-1).mean(-1).tolist() for v in (pkl,okl,nll)]
        if any(not torch.isfinite(torch.tensor(v)).all() for v in scalars):
            raise ValueError("Nonfinite original-vocab score found")
        docs.extend({"domain":d,"sequence":j,"KL_to_parent":float(p),"KL_to_3p109":float(o),
                     "dNLL_to_parent":float(n)} for (d,j),p,o,n in zip(keys,*scalars,strict=True))
    return docs


def objective(rows,base):
    by=defaultdict(list)
    for x,y in zip(rows,base,strict=True):
        if (x["domain"],x["sequence"])!=(y["domain"],y["sequence"]):
            raise ValueError("Matched behavioral objective inputs differ")
        by[x["domain"]].append(x["dNLL_to_parent"])
    macro=sum(sum(x)/len(x) for x in by.values())/len(by)
    safety=max(0.,max(sum(x)/len(x) for x in by.values())-.002)+max(0.,macro-.001)
    decay=(.30*max(x["KL_to_parent"] for x in rows if x["domain"]=="web")
          +.30*max(x["KL_to_parent"] for x in rows if x["domain"]!="web")
          +.25*sum(x["KL_to_parent"] for x in rows)/len(rows)
          +.15*max(0.,max(x["KL_to_3p109"]-y["KL_to_3p109"] for x,y in zip(rows,base,strict=True))))
    return safety,decay


def allocate(net,qk,pool,refs):
    baseline=true_losses(net,*refs)
    used=defaultdict(list)
    remaining=list(pool)
    receipt=[]
    for j in range(BUNDLES):
        variants=[]
        touched=set()
        for item in remaining:
            i=item["layer"]-1
            if i in touched or len(used[i])>=CAP:
                continue
            marked=(item["kv_group"],item["plane"])
            touched.add(i)
            prior.set_layer(net,qk,i,[*used[i],marked],True)
            rows=true_losses(net,*refs)
            variants.append({"item":item,"constraint_and_marginal_objective":objective(rows,baseline),
                             "paired_actual_loss_each_fit":rows})
            prior.set_layer(net,qk,i,used[i],True)
            if len(variants)==TRIALS:
                break
        best=min(variants,key=lambda a:(*a["constraint_and_marginal_objective"],a["item"]["score"],a["item"]["layer"]))
        item=best["item"]
        i=item["layer"]-1
        used[i].append((item["kv_group"],item["plane"]))
        prior.set_layer(net,qk,i,used[i],True)
        remaining.remove(item)
        receipt.append({"step":j+1,"winner":item,"trials":variants})
        print("All-attention real dual-parent candidate",j+1,item["layer"],best["constraint_and_marginal_objective"],flush=True)
    return {i:axes for i,axes in used.items() if axes},receipt


def run(plan,registered):
    path=plan["start"]["path"]
    make=lambda:OLD.value_loader.load_qwen_rank128_compact_value(path,DEV,SOURCE.STATE)
    net,base=make(),make()
    source=VALUES.sequence_inputs(plan["geometry_FIT_1344"])
    qk={i:(layer.self_attn.q_proj,layer.self_attn.k_proj) for i,layer in enumerate(net.model.layers)}
    cache=OLD.captures(net,source)
    _,pool=OLD.choose(OLD.local_scores(net,cache))
    del cache
    ref=OLD.EXCHANGE.QUALIFIED.native(DEV)
    batches=TAIL.decision_batches(plan["causal_joint_FIT_3584"])
    refs=TAIL.decision_reference(base,batches),TAIL.decision_reference(ref,batches)
    candidate,runs=allocate(net,qk,pool,refs)
    del refs
    if sum(map(len,candidate.values()))!=BUNDLES or 0 in candidate or sum(p.numel() for p in net.parameters())!=plan["parameters"]:
        raise ValueError("Physical model did not realize exact all-attention budget")
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"frozen_real_allocation":candidate,
          "shortlist_real_KV_and_O":pool,"true_native_per_step":runs})
    with patch.multiple(OLD,REPORT=REPORT,TARGET=TARGET,SAVE_VALUES=DELTA):
        OLD.export(net,plan,candidate,{})
    runtime=TARGET/"qk_shape_runtime.json"
    save(runtime,{"mode":"full_BF16_GEMM_transient_zero_scatter","Q_shape":[1536,1536],"K_shape":[256,1536],
         "persistent_parameters":plan["parameters"],"all_FFN":plan["start"]["ffn_intermediate_sizes"]})
    note=read(REPORT/"construction.json")
    base_state=load_file(Path(path)/"model.safetensors")
    new_state=load_file(TARGET/"model.safetensors")
    ffn=[k for k in base_state if ".mlp." in k]
    if len(ffn)!=84 or not all(torch.equal(base_state[k].view(torch.int16),new_state[k].view(torch.int16)) for k in ffn):
        raise ValueError("At least one frozen FFN tensor changed storage values")
    del base_state,new_state
    save(REPORT/"construction.json",{**note,"exact_shape_runtime_sha256":sha256(runtime),
                                      "all_BF16_FFN_tensors_bitwise_unchanged":len(ffn)})
    ready=native(DEV)
    control=make()
    qk_full={i:(ax.self_attn.q_proj,ax.self_attn.k_proj) for i,ax in enumerate(control.model.layers)}
    for i,key in candidate.items():
        prior.set_layer(control,qk_full,i,key,True,key_only=True)
    x=torch.tensor(list(source.values())[:2],device=DEV)
    with torch.inference_mode():
        expected=control(input_ids=x,use_cache=True)
        actual=ready(input_ids=x,use_cache=True)
        memory=net(input_ids=x,use_cache=True)
        choose=ready.generate(input_ids=x[:1,:64],attention_mask=torch.ones_like(x[:1,:64]),do_sample=False,max_new_tokens=8)
    logits=torch.equal(expected.logits.view(torch.int16),actual.logits.view(torch.int16))
    identical_reload=torch.equal(memory.logits.view(torch.int16),actual.logits.view(torch.int16))
    kv=all(torch.equal(a.view(torch.int16),b.view(torch.int16))
           for l,r in zip(expected.past_key_values.layers,actual.past_key_values.layers,strict=True)
           for a,b in ((l.keys,r.keys),(l.values,r.values)))
    if not logits or not identical_reload or not kv or choose.shape!=(1,72):
        raise ValueError("The committed native reduced checkpoint failed exact dense Q/zero-key counterpart")
    save(REPORT/"generation_probe.json",{"same_BF16_full_QK_vs_K_only":logits,"in_memory_vs_native_disk":identical_reload,
         "KV_bitwise":kv,"native_shape":list(actual.logits.shape),"greedy_tail":choose[0,-8:].tolist(),
         "construction_sha256":sha256(REPORT/"construction.json")})
    del expected,actual,memory,net
    static=defaultdict(list)
    for x in pool:
        i=x["layer"]-1
        if len(static[i])<CAP:
            static[i].append((x["kv_group"],x["plane"]))
        if sum(map(len,static.values()))==BUNDLES:
            break
    for i,v in qk_full.items():
        prior.set_layer(control,qk_full,i,static.get(i,[]),True)
    before=prior.native(DEV)
    arms={"qualified_3p1762":base,"prior_QK30_FFN20":before,"same_budget_QK35_static":control,
          "QK35_all_attention":ready}
    scopes=(("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
            ("original_probe",{(d,j+1):x for d,g in registered.items() for j,x in enumerate(g["probe"])}))
    result={}
    for label,cases in scopes:
        anchor=READOUT.run_reference(ref,cases,DEV)
        scores,costs={},{}
        for name,model in arms.items():
            n=sum(p.numel() for p in model.parameters())
            goal={"qualified_3p1762":plan["start"]["parameters"],
                  "prior_QK30_FFN20":plan["old_same_layout_near_budget"]["parameters"]}.get(name,plan["parameters"])
            if n!=goal:
                raise ValueError(f"Physical budget of {name} is {n}, expected {goal}")
            costs[name]=n
            scores[name]=READOUT.measure(model,name,DEV,cases,anchor)
        del anchor
        stat=VALUES.by_domain(cases,scores)
        gate={k:VALUES.verdict({d:{"constrained":row[k]} for d,row in stat.items()}) for k in arms}
        dest=REPORT/f"{label}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(dest,[r for rows in scores.values() for r in rows])
        result[label]={"native_probe_each_domain":stat,"gates":gate,"physical_param_count":costs,"raw_sha256":sha256(dest)}
        print("Native all-attention disjoint",label,gate,flush=True)
    passed=all(v["gates"]["QK35_all_attention"]["passed"] for v in result.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],"native_probes":result,
         "admitted_for_export":passed,"admitted_for_natural_qualification":passed,
         "fit_schedule_sha256":sha256(REPORT/"fit_schedule.json"),
         "static_allocation":{i:v for i,v in static.items() if v},
         "different_bundles_vs_static":sum(len(set(candidate.get(i,[]))^set(static.get(i,[]))) for i in set(candidate)|set(static))//2})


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
