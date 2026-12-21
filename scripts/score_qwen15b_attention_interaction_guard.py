"""Select 35 compact GQA bundles with complete two-swap native replay."""

import argparse
from collections import defaultdict
from hashlib import sha256 as digest
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

import score_qwen15b_attention_only_bundle35 as previous
from drydistill.eval_data import sha256
from drydistill.eval_run import save


OLD,SOURCE,VALUES,READOUT,DEV = previous.OLD,previous.SOURCE,previous.VALUES,previous.READOUT,previous.DEV
TAIL=previous.TAIL
REPORT=previous.REPORT.with_name("qwen15b_rank128_attention_interaction_guard")
WORK=previous.WORK.with_name(REPORT.name)
OUT,STRICT=REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM="rank128_value48_ffn112_bundle35_guard"
TARGET=WORK/ARM
BUNDLES,CAP,RELEASES,NEW_PER_RELEASE,FINALISTS=35,2,4,6,6
GUARD_NLL,GUARD_KL,GUARD_INTERACTION=.0025,.00030,.0025
C4_MARGIN=.000020
read=previous.read


def freeze():
    old_plan=read(previous.REPORT/"plan.json")
    start=old_plan["start"]
    approved=read(OLD.EXCHANGE.REPORT/"qualification_receipt.json")
    old_fit=read(previous.REPORT/"fit_schedule.json")
    _,registered,_,_=OLD.previous.DEPTH.prior.calibration.inputs()
    if (approved["qualification"]!="pass" or approved["parameters"]!=start["parameters"]
            or old_fit["plan_sha256"]!=sha256(previous.REPORT/"plan.json")):
        raise ValueError("Unexpected qualified parent or immutable train-only geometry")
    sources=((VALUES.REPORT/"plan.json","data"),(SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
             (SOURCE.history.qp.REPORT/"plan.json","samples"),(SOURCE.history.REPORT/"plan.json","samples"),
             (SOURCE.REPORT/"plan.json","data"),(OLD.PRIOR.REPORT/"plan.json","samples"),(OLD.previous.BASE.REPORT/"plan.json","data"),
             (OLD.EXCHANGE.BASE_FOLD.REPORT/"plan.json","data"),(TAIL.REPORT/"plan.json","data"),
             (OLD.EXCHANGE.REPORT/"plan.json","data"),(OLD.previous.REPORT/"plan.json","data"),
             (OLD.REPORT/"plan.json","data"),(previous.prior.REPORT/"plan.json","data"),(previous.REPORT/"plan.json","data"))
    ids,prefixes,windows=set(),set(),set()
    for path,key in sources:
        for by_domain in read(path)[key].values():
            for docs in by_domain.values():
                for x in docs:
                    if "id" in x:
                        ids.add(x["id"])
                        prefixes.add(x["normalized_prefix_sha256"])
                    windows.update(VALUES.shingles(x["input_ids"]))
    for group in registered.values():
        for seqs in group.values():
            for x in seqs:
                windows.update(VALUES.shingles(x))
    frozen_natural=OLD.EXCHANGE.REPORT/"fresh_capacity_screen/protocol.json"
    with (patch.object(SOURCE.fresh.S.scorer,"OUT",frozen_natural.parent),
          patch.object(SOURCE.fresh.S.replay,"save",lambda *_args,**_kwargs:None)):
        _,natural,_=SOURCE.fresh.S.replay.prepare_replay()
    for docs in natural.values():
        for k,seq in docs:
            ids.add(k)
            windows.update(VALUES.shingles(seq))
    for k,x in SOURCE.history.old_natural_inputs():
        ids.add(k)
        windows.update(VALUES.shingles(x))
    tok=Tokenizer.from_file(str(Path(start["path"])/"tokenizer.json"))
    cohorts={}
    for stage,length in (("fit_a",128),("fit_b",128),("blind_probe",256)):
        cohorts[stage]={d:[] for d in OLD.PRIOR.DOMAINS}
        for d,paths in VALUES.SOURCES.items():
            counts=(12,12) if stage=="blind_probe" and d=="web" else (
                (2,2) if stage=="blind_probe" else ((3,2) if d in ("web","en") else (1,1)))
            for i,path in enumerate((*paths,paths[0])):
                needed=counts[i] if i<len(paths) else sum(counts)-len(cohorts[stage][d])
                if not needed:
                    continue
                salt=f"qwen-interaction-guard-v1/{stage}/{d}/{path}/"
                docs=[json.loads(x) for x in path.read_text().splitlines()]
                n=0
                for row in sorted(docs,key=lambda r:digest((salt+r["id"]).encode()).digest()):
                    text=digest(VALUES.text_key(row["text"]).encode()).hexdigest()
                    if row["id"] in ids or text in prefixes:
                        continue
                    tokens=tok.encode(row["text"],add_special_tokens=False).ids[:length]
                    ws=VALUES.shingles(tokens)
                    if len(tokens)!=length or ws & windows:
                        continue
                    cohorts[stage][d].append({"id":row["id"],"input_ids":tokens,"path":str(path),
                         "normalized_prefix_sha256":text,"source_text_sha256":digest(row["text"].encode()).hexdigest()})
                    ids.add(row["id"])
                    prefixes.add(text)
                    windows.update(ws)
                    n+=1
                    if n==needed:
                        break
                if n!=needed and (d=="web" or i==len(paths)):
                    raise ValueError(f"Genuinely disjoint {stage}/{d} docs depleted at {path}")
    refs=(Path(__file__),Path(previous.__file__),Path(OLD.__file__),Path(TAIL.__file__),Path(READOUT.__file__),
          previous.REPORT/"fit_schedule.json",OLD.EXCHANGE.REPORT/"qualification_receipt.json",frozen_natural,
          *(p for p,_ in sources),*(p for groups in VALUES.SOURCES.values() for p in groups))
    rule={"start":start,"teacher":old_plan["teacher"],"teacher_parameters":old_plan["teacher_parameters"],
          "parameters":start["parameters"]-previous.DELTA,"source_sha256":{str(p):sha256(p) for p in refs},
          "data":{**cohorts,"fit":{d:[*cohorts["fit_a"][d],*cohorts["fit_b"][d]] for d in cohorts["fit_a"]}},
          "immutable_geometry_fit_inputs":1344,"additional_training_inputs":5120,
          "selection":"Derive static 35 only from the earlier TRAINING geometry ledger, which has no test scores in this worker. "
                      "On FIT-A, restore each of 35 static deletions individually with true full-vocab BF16 native readout. "
                      "Prioritize four restorations by improvements in C4, worst non-C4, and macro KL. For each take the "
                      "six best still available local geometrical bundles and measure equal-budget physical substitutions "
                      "in FIT-A. Select top six distinct single exchanges including the best first from each release, "
                      "then compare each compatible two-exchange candidate directly on FIT-A and separately on FIT-B. "
                      "Record actual vs additive single-exchange NLL on every document. Choose one feasible candidate "
                      "with minimum worst over split C4 mean KL, then worst over split any-domain KL; no old or new "
                      "evaluation affects the final mask. At most two bundles per layer, first fixed, only Q/K physical rows.",
          "train_guard":{"max_document_KL_step":GUARD_KL,"max_domain_NLL_step":GUARD_NLL,
                         "max_per_document_interaction_nll":GUARD_INTERACTION,"minimum_C4_peak_split_gain":C4_MARGIN,
                         "reject_procedure":"Actual joint min-max wins among feasible candidates. Singles remain acceptable "
                                            "when pair interaction fails. If no real substitution passes, retain the least "
                                            "violating distinct candidate only as an unqualified intervention and block promotion."},
          "native":"Physically shortened Q and K weights, original persistent bias width with zero inactive K coordinates; "
                   "transient original BF16 GEMM shape and no persisted additional rows. Every FFN tensor identical.",
          "gate":"New independent 48 docs (24 C4) and old registered probe unchanged .005 domains/.002 macro "
                 "true NLL + .003 full-vocab KL against original qualified 3.109. FIT guard must pass first. "
                 "Natural256/800/full utility gates only after all conditions hold."}
    file=REPORT/"plan.json"
    if file.exists():
        if read(file)!=rule:
            raise ValueError("The joint-interaction plan or frozen data changed")
    else:
        save(file,rule)
    return rule,registered,old_fit


def original_static(ledger):
    group=defaultdict(list)
    full=[]
    for row in ledger["shortlist_real_KV_and_O"]:
        axis=(row["layer"]-1,row["kv_group"],row["plane"])
        full.append((row["score"],axis))
        if len(group[axis[0]])<CAP and sum(map(len,group.values()))<BUNDLES:
            group[axis[0]].append(axis[1:])
    out=frozenset((i,*r) for i,rs in group.items() for r in rs)
    if len(out)!=BUNDLES or any(i==0 for i,_,_ in out):
        raise ValueError("The static training-only seed differs from its expected geometry")
    return out,full


def legal(s):
    n=defaultdict(int)
    for i,_,_ in s:
        n[i]+=1
    return len(s) in (BUNDLES,BUNDLES-1) and max(n.values())<=CAP and not n[0]


def dims(s):
    state=defaultdict(list)
    for i,g,k in sorted(s):
        state[i].append((g,k))
    return dict(state)


def install(net, qk, current, wanted):
    before,after=dims(current),dims(wanted)
    for i in set(before)|set(after):
        if before.get(i,[])!=after.get(i,[]):
            previous.prior.set_layer(net,qk,i,after.get(i,[]),True)
    return wanted


def domain_table(rows,std=None):
    by=defaultdict(list)
    for i,x in enumerate(rows):
        if std is not None and (x["domain"],x["document"])!=(std[i]["domain"],std[i]["document"]):
            raise ValueError("The FIT trial was not paired")
        by[x["domain"]].append((x["KL"],x["dNLL"]-(std[i]["dNLL"] if std is not None else 0.)))
    return {d:[sum(v)/len(seq) for v in zip(*seq,strict=True)] for d,seq in by.items()}


def criterion(rows,baseline):
    table=domain_table(rows,baseline)
    violation=max(0.,max(v[1] for v in table.values())-GUARD_NLL)
    return violation,table["web"][0],max(v[0] for v in table.values())


def actual_selection(net,qk,seed,local,ref_a,ref_b):
    active=install(net,qk,frozenset(),seed)
    aa=TAIL.measure_decision(net,ref_a)
    bb=TAIL.measure_decision(net,ref_b)
    losses=[]
    for axis in sorted(seed):
        active=install(net,qk,active,seed-{axis})
        rows=TAIL.measure_decision(net,ref_a)
        table=domain_table(rows)
        risk=.60*table["web"][0]+.25*max(z[0] for d,z in table.items() if d!="web")+.15*sum(x[0] for x in table.values())/len(table)
        losses.append({"axis":axis,"score":risk,"documents":rows})
    releases=sorted(losses,key=lambda z:(z["score"],z["axis"]))[:RELEASES]
    options=[]
    for r in releases:
        gone=r["axis"]
        small=[]
        for rank,new in local:
            if new in seed:
                continue
            mask=(seed-{gone})|{new}
            if not legal(mask):
                continue
            active=install(net,qk,active,mask)
            result=TAIL.measure_decision(net,ref_a)
            small.append({"restore":gone,"delete":new,"original_local_score":rank,"fit_a":result,
                          "objective_fit_a":criterion(result,aa)})
            if len(small)==NEW_PER_RELEASE:
                break
        options.extend(small)
    sorted_singles=sorted(options,key=lambda z:(*z["objective_fit_a"],z["original_local_score"],z["restore"],z["delete"]))
    first={}
    for arm in sorted_singles:
        first.setdefault(arm["restore"],arm)
    shortlist=list(first.values())
    shortlist+= [x for x in sorted_singles if x not in shortlist][:FINALISTS-len(shortlist)]
    arms=[]
    for i,single in enumerate(shortlist):
        mask=(seed-{single["restore"]})|{single["delete"]}
        active=install(net,qk,active,mask)
        single["fit_b"]=TAIL.measure_decision(net,ref_b)
        arms.append({"substitutions":[i],"mask":mask,"fit_a":single["fit_a"],"fit_b":single["fit_b"]})
    for (i,a),(j,b) in combinations(enumerate(shortlist),2):
        mask=(seed-{a["restore"],b["restore"]})|{a["delete"],b["delete"]}
        if len({a["restore"],b["restore"],a["delete"],b["delete"]})!=4 or len(mask)!=BUNDLES or not legal(mask):
            continue
        active=install(net,qk,active,mask)
        arms.append({"substitutions":[i,j],"mask":mask,"fit_a":TAIL.measure_decision(net,ref_a),
                     "fit_b":TAIL.measure_decision(net,ref_b)})
    for arm in arms:
        violations=0.
        terms={}
        for label,base in (("fit_a",aa),("fit_b",bb)):
            trial=arm[label]
            max_doc=max(x["KL"]-y["KL"] for x,y in zip(trial,base,strict=True))
            obj=criterion(trial,base)
            if len(arm["substitutions"])==2:
                s,t=[shortlist[x][label] for x in arm["substitutions"]]
                effects=[x["dNLL"]-u["dNLL"]-v["dNLL"]+b["dNLL"] for x,u,v,b in zip(trial,s,t,base,strict=True)]
                interaction=max(effects)
            else:
                interaction=0.
            violations+=obj[0]+max(0.,max_doc-GUARD_KL)+max(0.,interaction-GUARD_INTERACTION)
            terms[label]={"C4_KL":obj[1],"worst_domain_KL":obj[2],"max_doc_KL_change":max_doc,
                          "NLL_domain_guard_violation":obj[0],"worst_joint_NLL_interaction":interaction}
        peak=max(v["C4_KL"] for v in terms.values())
        needs=max(domain_table(aa)["web"][0],domain_table(bb)["web"][0])-C4_MARGIN
        violations+=max(0.,peak-needs)
        arm["guard_violation"]=violations
        arm["terms"]=terms
        arm["rank_key"]=(violations,peak,max(v["worst_domain_KL"] for v in terms.values()))
    best=min(arms,key=lambda a:(*a["rank_key"],a["substitutions"]))
    active=install(net,qk,active,best["mask"])
    for arm in arms:
        arm["mask"]=sorted(arm["mask"])
    extra={"seed_FIT_a":aa,"seed_FIT_b":bb,"isolated_35_restorations":losses,"single_swaps":options,"shortlist":shortlist,
           "actual_finalist_joint_trials":arms,"winner":best,"guard_pass":best["guard_violation"]==0.}
    return active,extra


def native(device):
    rec=read(REPORT/"construction.json")
    if sha256(Path(rec["path"])/"qk_shape_runtime.json")!=rec["exact_shape_runtime_sha256"]:
        raise ValueError("Stored original-shape runtime recipe changed")
    with patch.object(OLD.value_loader,"install_modules",previous.prior.structure):
        return OLD.value_loader.load_qwen_rank128_compact_value(rec["path"],device,SOURCE.STATE)


def run(plan,registered,ledger):
    make=lambda:OLD.value_loader.load_qwen_rank128_compact_value(plan["start"]["path"],DEV,SOURCE.STATE)
    model,baseline=make(),make()
    qk={i:(b.self_attn.q_proj,b.self_attn.k_proj) for i,b in enumerate(model.model.layers)}
    seed,local=original_static(ledger)
    reference=OLD.EXCHANGE.QUALIFIED.native(DEV)
    ra=TAIL.decision_reference(reference,TAIL.decision_batches(plan["data"]["fit_a"]))
    rb=TAIL.decision_reference(reference,TAIL.decision_batches(plan["data"]["fit_b"]))
    fixed,evidence=actual_selection(model,qk,seed,local,ra,rb)
    del ra,rb
    if len(fixed)!=BUNDLES or sum(p.numel() for p in model.parameters())!=plan["parameters"] or fixed==seed:
        raise ValueError("Did not create a distinct physical 35 bundle candidate")
    schedule=dims(fixed)
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"static_only_geometry_seed":sorted(seed),
         "real_selected_bundles":schedule,**evidence})
    with patch.multiple(OLD,TARGET=TARGET,REPORT=REPORT,SAVE_VALUES=previous.DELTA):
        OLD.export(model,plan,schedule,{})
    side=TARGET/"qk_shape_runtime.json"
    save(side,{"mode":"full_BF16_GEMM_transient_zero_scatter","Q_shape":[1536,1536],"K_shape":[256,1536],
         "identical_old_FFN":True,"parameters":plan["parameters"]})
    a,b=load_file(Path(plan["start"]["path"])/"model.safetensors"),load_file(TARGET/"model.safetensors")
    ffn=[k for k in a if ".mlp." in k]
    if len(ffn)!=84 or any(not torch.equal(a[k].view(torch.int16),b[k].view(torch.int16)) for k in ffn):
        raise ValueError("An FFN physical tensor changed")
    del a,b
    info=read(REPORT/"construction.json")
    save(REPORT/"construction.json",{**info,"exact_shape_runtime_sha256":sha256(side),
                                     "all_84_FFN_BF16_exact":True})
    final=native(DEV)
    x=torch.tensor([v["input_ids"] for v in plan["data"]["fit_a"]["web"][:2]],device=DEV)
    with torch.inference_mode():
        aa=model(input_ids=x,use_cache=True)
        bb=final(input_ids=x,use_cache=True)
        logit=torch.equal(aa.logits.view(torch.int16),bb.logits.view(torch.int16))
        kv=all(torch.equal(q.view(torch.int16),z.view(torch.int16)) for left,right in zip(aa.past_key_values.layers,bb.past_key_values.layers,strict=True)
               for q,z in ((left.keys,right.keys),(left.values,right.values)))
        response=final.generate(input_ids=x[:1,:64],attention_mask=torch.ones_like(x[:1,:64]),do_sample=False,max_new_tokens=8)
    if not logit or not kv or response.shape!=(1,72):
        raise ValueError("Saved interaction-aware compact artifact is not exact native reload")
    save(REPORT/"generation_probe.json",{"full_BF16_logits_equal":logit,"all_KV_bitwise_equal":kv,"native_shape":list(aa.logits.shape),
         "greedy_continuations":response[0,-8:].tolist(),"construction_sha256":sha256(REPORT/"construction.json")})
    del aa,bb
    install(model,qk,fixed,seed)
    earlier=previous.native(DEV)
    roles={"qualified_3p1762":baseline,"static_35":model,"prior_sequential_35":earlier,"interaction_guarded_35":final}
    output={}
    panels=(("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
            ("original_probe",{(d,j+1):x for d,g in registered.items() for j,x in enumerate(g["probe"])}))
    for label,seq in panels:
        teacher=READOUT.run_reference(reference,seq,DEV)
        raw,cost={},{}
        for arm,net in roles.items():
            cnt=sum(p.numel() for p in net.parameters())
            goal=plan["start"]["parameters"] if arm=="qualified_3p1762" else plan["parameters"]
            if cnt!=goal:
                raise ValueError(f"Wrong actual physical {arm} size")
            cost[arm]=cnt
            raw[arm]=READOUT.measure(net,arm,DEV,seq,teacher)
        del teacher
        stats=VALUES.by_domain(seq,raw)
        gates={arm:VALUES.verdict({d:{"constrained":row[arm]} for d,row in stats.items()}) for arm in roles}
        dest=REPORT/f"{label}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(dest,[x for rows in raw.values() for x in rows])
        output[label]={"native_probe_each_domain":stats,"gates":gates,"physical_param_count":cost,"raw_sha256":sha256(dest)}
        print("Frozen interaction-guard verdict",label,gates,flush=True)
    train_ok = evidence["guard_pass"]
    admit=train_ok and all(x["gates"]["interaction_guarded_35"]["passed"] for x in output.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],"native_probes":output,
         "fit_schedule_sha256":sha256(REPORT/"fit_schedule.json"),"passed_training_guard":train_ok,
         "admitted_for_export":admit,"admitted_for_natural_qualification":admit})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","export","fresh","run","utility"))
    a=p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if a.action in ("freeze","export"):
        prepared=freeze()
        if a.action=="export" and not (REPORT/"static_rank_transfer.json").exists():
            run(*prepared)
    else:
        with patch.multiple(SOURCE,REPORT=REPORT,WORK=WORK,OUT=OUT,STRICT=STRICT,ARM=ARM,native=native):
            SOURCE.continue_gate(a.action)
