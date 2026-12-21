"""Allocate 400 exact rows by fixed multilingual training-context marginal value."""

import argparse
import csv
import gc
import json
import math
import shutil
import unicodedata
from collections import defaultdict
from hashlib import sha256 as digest
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from eval_qwen15b_retied_tail_followup import baseline_inputs
from report_query_frontier import relative,save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from score_qwen15b_asymmetric_vocabulary import OLMO,PCA,REPORT as ASYMMETRIC,fresh_c4
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_late_ffn_exchange import ARM as STRONG,REPORT as LATE
from score_qwen15b_multilingual_ffn import SETTINGS,check_rows,formal
from score_qwen15b_rank128_refit import ARM as RAW128,MORE_OLMO,REPORT as R128
from score_qwen15b_rank128_script_repair import ARM as OLD,PAIRS,REPORT as FIRST_REPAIR,known_lines,normalize
from score_qwen15b_rank512_fisher import REPORT as FISHER,check_files,install_link
from score_qwen15b_rank512_target_pca import CAUSAL,EXACT,EXCHANGE,PRIOR,SIZE,TEACHER,WINDOW,old_training
from score_qwen15b_retied_output_tail import ARM as SOURCE_TOKENIZER,RADIUS,REPORT as RETIED
from score_qwen15b_vocab_subspace import ASSETS,EMBED,FILES,hash_weight,model_for,read,token_hash
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches,score_task,wiki_windows

REPORT=PRIOR.parent/"qwen15b_rank128_target_allocation"
WORK=Path("/tmp/dry_disutil_20261218/qwen15b_rank128_target_allocation")
ARM="rank128_target_weighted_exact"
QUOTA={"ar":160,"ru":104,"zh":96,"web":40}
RANK,WIDTH,ROWS,COUNT=128,1536,25570,1497373952
TRAIN_CAP,FRESH_DOCS=6144,72


def open_source_manifest(files):
    for row in files:
        f=Path(row["file"])
        if sha256(f)!=row["sha256"]:
            raise ValueError(f"Changed pinned OPUS source rows: {f}")
        loaded=read(f)["rows"]
        if [r["row_idx"]for r in loaded]!=list(range(row["offset"],row["offset"]+row["length"])):
            raise ValueError(f"Noncontiguous fixed publication rows: {f}")
        yield row,loaded


def freeze_language_sources(args,tok,earlier_train):
    manifest=args.work/"opus_raw/manifest.json"
    raw=read(manifest)
    if raw["revision"]!="805090dc28bf78897da9641cdf08b61287580df9" or raw["split"]!="train":
        raise ValueError("Incorrect official OPUS source")
    old_manifest=Path(read(FIRST_REPAIR/"plan.json")["fresh_languages"]["manifest"])
    old_records=read(old_manifest)["raw_future_evaluation_only"]
    blocked,refs=known_lines(earlier_train,tok)
    refs.extend((manifest,old_manifest))
    old_ranges={(k["pair"],j)for k in old_records for j in range(k["offset"],k["offset"]+k["length"])}
    for rec in old_records:
        path=Path(rec["path"])
        if sha256(path)!=rec["sha256"]:
            raise ValueError("The prior independently evaluated language sources changed")
        refs.append(path)
        blocked.update(normalize(s)for row in read(path)["rows"]for s in row["row"]["translation"].values())
    pools=defaultdict(list)
    for row,records in open_source_manifest(raw["files"]):
        new={(row["pair"],r["row_idx"])for r in records}
        if new & old_ranges:
            raise ValueError("Training/evaluation source row range intersects older repair raw language data")
        refs.append(Path(row["file"]))
        pools[(row["use"],row["pair"])].extend(records)
    for pair in PAIRS.values():
        old={r["row_idx"]for r in pools[("fit_only",pair)]}
        new={r["row_idx"]for r in pools[("independent_evaluation",pair)]}
        if old&new:
            raise ValueError("Our training-only and evaluation OPUS ranges overlap")
    heldout_exclusions=set(blocked)
    training={}
    training_notes={}
    for lang in ("ar","ru","zh"):
        records=sorted(pools[("fit_only",PAIRS[lang])],key=lambda r:digest(
            f"qwen-target-allocation-fit-only-{lang}/{r['row_idx']}".encode()).digest())
        used=set(blocked)
        groups=[]
        documents=[]
        current=[]
        remaining=TRAIN_CAP
        for other in records:
            line=other["row"]["translation"][lang].strip()
            norm=normalize(line)
            if len(norm)<8 or norm in used:
                continue
            used.add(norm)
            current.append((other["row_idx"],line,norm))
            if len(current)!=8:
                continue
            query="\n".join(x[1]for x in current)
            ids=tok.encode(query,add_special_tokens=False).ids[:min(256,remaining)]
            if len(ids)>=24:
                groups.append({"source_rows":[r[0]for r in current],"token_sha256":token_hash(ids),"context_positions":len(ids),
                               "line_normalized_sha256":[digest(x[2].encode()).hexdigest()for x in current]})
                documents.append(ids)
                heldout_exclusions.update(x[2]for x in current)
                remaining-=len(ids)
            current=[]
            if remaining<24:
                break
        size=sum(map(len,documents))
        if not 4096<=size<=TRAIN_CAP:
            raise ValueError(f"Insufficient fit-only {lang} positions: {size}")
        training[lang]=documents
        training_notes[lang]={"records":groups,"context_positions":size,"positions_upper_limit":TRAIN_CAP}
    training["web"]=earlier_train["web"][:4]
    training_notes["web"]={"source":"first four original frozen Web training docs","token_sha256":token_hash(training["web"]),
                           "context_positions":sum(map(len,training["web"])),"positions_upper_limit":2048}
    holdout={}
    holdout_notes={}
    for lang,pair in PAIRS.items():
        candidates=sorted(pools[("independent_evaluation",pair)],key=lambda r:digest(
            f"qwen-target-allocation-independent-{lang}/{r['row_idx']}".encode()).digest())
        seen=set(heldout_exclusions)
        sequence=[]
        docs=[]
        note=[]
        skipped=0
        for row in candidates:
            line=row["row"]["translation"][lang].strip()
            norm=normalize(line)
            if len(norm)<8 or norm in seen:
                skipped+=1
                continue
            seen.add(norm)
            sequence.append((row["row_idx"],line,norm))
            if len(sequence)!=4:
                continue
            text="\n".join(x[1]for x in sequence)
            ids=tok.encode(text,add_special_tokens=False).ids[:512]
            if len(ids)>=32:
                name=f"allocation-opus-{lang}-{len(docs):03d}"
                note.append({"id":name,"official_source_row_ids":[x[0]for x in sequence],"targets":len(ids)-1,
                             "token_sha256":token_hash(ids),
                             "normalized_line_sha256":[digest(x[2].encode()).hexdigest()for x in sequence]})
                docs.append((name,ids))
            sequence=[]
            if len(docs)==FRESH_DOCS:
                break
        if len(docs)!=FRESH_DOCS:
            raise ValueError(f"Insufficient independent {lang} documents: {len(docs)}")
        holdout[lang]=docs
        holdout_notes[lang]={"documents":note,"source_pair":pair,"excluded_before_limit":skipped}
    return training,holdout,{"records":training_notes,"blocked_prior_sentences":len(blocked)},{
        "records":holdout_notes,"blocked_known_and_current_fit_sentences":len(heldout_exclusions),
        "official_manifest":str(manifest)},refs


def freeze(args):
    raw=read(R128/"plan.json")
    late=read(LATE/"plan.json")
    old=read(FIRST_REPAIR/"plan.json")
    asym,fisher,retied,web,causal,pca=(read(x/"plan.json")for x in (ASYMMETRIC,FISHER,RETIED,EXCHANGE,CAUSAL,PCA))
    original=Path(raw["work"])/RAW128
    tokenizer=Tokenizer.from_file(str(original/"tokenizer.json"))
    earlier=old_training(web,tokenizer)
    for d,rows in earlier.items():
        if token_hash(rows)!=raw["training_only"][d]["token_sha256"]:
            raise ValueError("Wrong registered historical train references")
    train,holdout,train_manifest,heldout_manifest,language_refs=freeze_language_sources(args,tokenizer,earlier)
    recent_olmo=tuple(x for x in (RADIUS,*MORE_OLMO)if (x/"plan.json").exists())
    history=fisher["fresh_c4"]["records"]+asym["fresh_c4"]["records"]+retied["fresh_c4"]["records"]
    history+=late["fresh_c4"]["records"]+raw["fresh_c4"]["records"]+old["fresh_c4"]["records"]
    history+=[r for root in recent_olmo for r in read(root/"plan.json")["fresh"]["records"]]
    fresh,windows=fresh_c4({**fisher,"fresh_c4":{"records":history}},pca,web,causal,tokenizer)
    for row in fresh["records"]:
        row["id"]=row["id"].replace("asymmetric","rank128-allocation")
    windows=[(name.replace("asymmetric","rank128-allocation"),ids)for name,ids in windows]
    previous=read(FIRST_REPAIR/"construction.json")
    sources=[Path(__file__),Path("scripts/fetch_qwen15b_rank128_allocation_opus.py"),*[
              r/"plan.json"for r in (R128,FIRST_REPAIR,LATE,RETIED,ASYMMETRIC,FISHER,CAUSAL,EXCHANGE,PCA,OLMO,*recent_olmo)],
             FIRST_REPAIR/"construction.json",FIRST_REPAIR/"confirmation/per_document.csv",FIRST_REPAIR/"confirmation/decisions.json",
             R128/"construction.json",LATE/"construction.json",EXACT/"construction.json",
             Path("scripts/score_qwen15b_rank128_script_repair.py"),Path("scripts/score_qwen15b_multilingual_ffn.py"),
             Path("scripts/eval_qwen15b_retied_tail_followup.py"),Path("src/drydistill/eval_score.py"),
             Path("src/drydistill/qwen_vocab_subspace.py"),Path("scripts/report_query_frontier.py"),*language_refs]
    return {**{k:raw[k]for k in("source","source_sha256","teacher_parameters","factorial_inputs","comparison_cache",
                          "original_rank512_raw_scores","exact_prototypes","exact_prototypes_files","old_hard_C4")},
            "work":str(args.work),"device":args.device,"parameters":{ARM:COUNT,OLD:previous["parameters"],STRONG:late["parameters"][STRONG]},
            "source_rank128":{"path":str(original),"files":read(R128/"construction.json")["files"][RAW128]},
            "controls":{OLD:{"path":str(Path(old["work"])/OLD),"files":previous["files"][OLD]},
                        STRONG:{"path":raw["control_path"],"files":raw["control_files"]}},
            "fixed_counts":{"exact_promotions":400,"rank":RANK,"additional_per_row":WIDTH-RANK,"groups":QUOTA},
            "objective":"Within each group score exact single-low-row recovery under all logical aliases in the full softmax. "
                "Compute delta=teacher logit minus current rank128, p=teacher mass, q=current mass, "
                "(.75*p+.25*true_next_token)*delta-log(1+q*expm1(delta)). "
                "Mean per group on that group's training texts, use .85 score percentile and .15 ordinary exact-weight "
                "residual percentile. Arabic first, then Cyrillic, then CJK/Hiragana/Katakana/Hangul, then Web; "
                "stable physical row ordering for ties. No model rank change, no refit, no previous heldout ID usage.",
            "fit_only_opus_and_web":train_manifest,"fresh_language":heldout_manifest,"fresh_c4":fresh,
            "previous_independent_language":old["fresh_languages"],
            "gates":{"new_c4_teacher_upper_pct_max":2,"new_each_six_teacher_upper_pct_max":2,
                     "known_hard_c4_teacher_upper_pct_max":2,"previous_two_six_gates_teacher_upper_pct_max":2,
                     "original_utility_only_if_all":True},
            "reference_sha256":{str(f):sha256(f)for f in sources}},train,windows,holdout


def identify(tok,info):
    threshold=info["physical_size"]
    priority={"web":0,"zh":1,"ru":2,"ar":3}
    script=["web"]*ROWS
    for i,b in enumerate(info["tail_to_prototype"]):
        if b<threshold:
            continue
        labels=[unicodedata.name(c,"")for c in tok.decode([i],skip_special_tokens=False)]
        proposed="web"
        if any("ARABIC" in t for t in labels):
            proposed="ar"
        elif any("CYRILLIC" in t for t in labels):
            proposed="ru"
        elif any(any(key in t for key in ("CJK","HIRAGANA","KATAKANA","HANGUL"))for t in labels):
            proposed="zh"
        index=b-threshold
        if priority[proposed]>priority[script[index]]:
            script[index]=proposed
    return script


@torch.inference_mode()
def build(args,plan,training):
    prior=Path(plan["source_rank128"]["path"])
    source=Path(plan["source"])
    exact=Path(plan["exact_prototypes"])
    check_files(source,plan["source_sha256"])
    check_files(exact,plan["exact_prototypes_files"])
    check_files(prior,plan["source_rank128"]["files"])
    install_link(args.work/RAW128,prior)
    net=model_for(args,RAW128)
    head=net.lm_head
    device=args.device
    info=read(prior/"mapping.json")
    tok=Tokenizer.from_file(str(prior/"tokenizer.json"))
    labels=identify(tok,info)
    old_indices=torch.tensor(info["subspace_original_physical_ids"],device=device)
    alias=torch.tensor(read(exact/"mapping.json")["tail_to_prototype"],device=device)
    first=torch.full((int(alias.max())+1,),SIZE,device=device,dtype=torch.long)
    first.scatter_reduce_(0,alias,torch.arange(SIZE,device=device),reduce="amin")
    first=first[old_indices]
    with safe_open(source/"model.safetensors",framework="pt")as file:
        teacher=file.get_tensor(EMBED).to(device)
    with safe_open(exact/"model.safetensors",framework="pt")as file:
        vectors=file.get_slice(EMBED)[:].index_select(0,old_indices.cpu()).to(device)
    if head.coefficients.shape!=(ROWS,RANK) or not vectors.view(torch.int16).equal(teacher[first].view(torch.int16)):
        raise ValueError("Wrong physical rank128 source or original teacher weight")
    table=head.weight.size(0)
    mult=torch.bincount(head.logical_rows,minlength=table+ROWS).float()
    log_mult=mult.log()
    residual=(vectors.float()-head.coefficients.float()@head.basis.float()).square().sum(1)
    pick,detail=[],[]
    coverage={}
    for group,n_to_keep in QUOTA.items():
        positions=sum(len(ids)-1 for ids in training[group])
        avg=torch.zeros(ROWS,dtype=torch.float64,device=device)
        actual=torch.zeros(ROWS,dtype=torch.long,device=device)
        for window in training[group]:
            ids=torch.tensor(window,device=device)
            h=net.model(input_ids=ids[None],use_cache=False).last_hidden_state[0,:-1].contiguous()
            teacher_logit=linear(h,teacher).float()
            exact_logit=teacher_logit.index_select(1,first)
            exact_p=(exact_logit-teacher_logit.logsumexp(1,keepdim=True)+log_mult[table:]).exp().clamp_max(1)
            dense=linear(h,head.weight).float()
            lowered=linear(linear(h,head.basis),head.coefficients).float()
            combined=torch.logaddexp((dense+log_mult[:table]).logsumexp(1,keepdim=True),
                                      (lowered+log_mult[table:]).logsumexp(1,keepdim=True))
            current_p=(lowered+log_mult[table:]-combined).exp().clamp_max(1)
            delta=exact_logit-lowered
            normalizer=(current_p*delta.expm1()).clamp_min(-1+1e-7).log1p()
            gain=.75*exact_p*delta-normalizer
            low=head.logical_rows[ids[1:]]-table
            mask=low.ge(0)
            gain[mask,low[mask]]+=.25*delta[mask,low[mask]]
            avg+=gain.sum(0,dtype=torch.float64)/positions
            actual+=torch.bincount(low[mask],minlength=ROWS)
        eligible=torch.tensor([i for i,value in enumerate(labels)if value==group],device=device)
        if not avg.isfinite().all() or len(eligible)<n_to_keep:
            raise ValueError("Nonfinite rank or script quota unavailable")
        hot=avg[eligible].argsort(stable=True).argsort().double()/(len(eligible)-1)
        cold=residual[eligible].argsort(stable=True).argsort().double()/(len(eligible)-1)
        blend=.85*hot+.15*cold
        order=blend.argsort(descending=True,stable=True)[:n_to_keep]
        wins=eligible[order]
        pick.append(wins.cpu())
        detail.extend({"group":group,"eligible":len(eligible),"ordinal":k+1,"low_rank_row":int(wins[k]),
                       "teacher_exact_prototype_id":int(old_indices[wins[k]]),"logical_representative":int(first[wins[k]]),
                       "training_actual_targets_for_row":int(actual[wins[k]]),"training_expected_nll_gain":float(avg[wins[k]]),
                       "static_weight_square_error":float(residual[wins[k]]),"blended_percentile":float(blend[ordinal])}
                      for k,ordinal in enumerate(order.cpu().tolist()))
        coverage[group]={"next_token_positions":positions,"all_actual_low_rank_targets":int(actual.sum()),
                         "eligible_actual_low_rank_targets":int(actual[eligible].sum()),
                         "exact_promoted_actual_targets":int(actual[wins].sum())}
        print("Target allocation training-only",group,coverage[group],flush=True)
    rows=torch.cat(pick).sort().values
    flag=torch.zeros(ROWS,dtype=torch.bool)
    flag[rows]=True
    remain=(~flag).nonzero().flatten()
    boundary=table+len(rows)
    remap=torch.arange(table+ROWS)
    remap[table+rows]=torch.arange(table,boundary)
    remap[table+remain]=torch.arange(boundary,boundary+len(remain))
    logical=remap[head.logical_rows.cpu()]
    exact_append=vectors[rows.to(device)].cpu()
    c=head.coefficients.detach().cpu().index_select(0,remain)
    basis=head.basis.detach().cpu()
    del teacher,teacher_logit,dense,lowered,net,head,vectors
    gc.collect()
    torch.cuda.empty_cache()
    model=load_file(prior/"model.safetensors")
    model[EMBED]=torch.cat((model[EMBED],exact_append))
    count=sum(x.numel()for x in model.values())+basis.numel()+c.numel()
    if len(rows)!=400 or count!=COUNT or count>=.97*plan["teacher_parameters"]:
        raise ValueError("The frozen >=3% promotion count changed")
    path=args.work/ARM
    path.mkdir(exist_ok=True)
    for name in ASSETS:
        shutil.copyfile(prior/name,path/name)
    save(path/"config.json",{**read(prior/"config.json"),"vocab_size":boundary})
    save_file(model,path/"model.partial",metadata={"format":"pt"})
    (path/"model.partial").replace(path/"model.safetensors")
    save_file({"basis":basis,"coefficients":c},path/"vocabulary.safetensors",metadata={"format":"pt"})
    lock=sha256(args.report/"plan.json")
    save(path/"mapping.json",{**info,"factor_fit":ARM,"parameters":count,"physical_size":boundary,
                             "subspace_rows":len(remain),"tail_to_prototype":logical.tolist(),"plan_sha256":lock,
                             "model_sha256":hash_weight(path/"model.safetensors"),
                             "restored_target_weighted_exact_rank128_rows":rows.tolist(),
                             "subspace_original_physical_ids":[info["subspace_original_physical_ids"][i]for i in remain.tolist()]})
    with safe_open(prior/"model.safetensors",framework="pt")as original,safe_open(path/"model.safetensors",framework="pt")as actual:
        same=set(original.keys())-{EMBED}
        if (set(original.keys())!=set(actual.keys()) or any(not original.get_tensor(k).view(torch.int16).equal(
                actual.get_tensor(k).view(torch.int16))for k in same) or
                not original.get_tensor(EMBED).view(torch.int16).equal(actual.get_slice(EMBED)[:table].view(torch.int16))):
            raise ValueError("Previously exact rows or the entire FFN backbone changed")
    del model
    loaded=model_for(args,ARM)
    ids=torch.cat((torch.tensor(training["web"][0][:16],device=device),first[rows[:2].to(device)]))[None]
    result=loaded(input_ids=ids,logits_to_keep=1,use_cache=True).logits
    v,h=loaded.get_input_embeddings(),loaded.lm_head
    if (sum(x.numel()for x in loaded.parameters())!=COUNT or loaded.dtype!=torch.bfloat16
            or result.shape!=(1,1,SIZE) or not result.isfinite().all()
            or any(getattr(v,key)is not getattr(h,key)for key in ("weight","basis","coefficients"))
            or not v.weight[table:].cpu().view(torch.int16).equal(exact_append.view(torch.int16))
            or not h.basis.cpu().view(torch.int16).equal(basis.view(torch.int16))
            or not h.coefficients.cpu().view(torch.int16).equal(c.view(torch.int16))
            or not h.logical_rows.cpu().equal(logical)):
        raise ValueError("Native BF16 repaired model lost its fixed physical layout")
    del loaded,v,h
    gc.collect()
    torch.cuda.empty_cache()
    csv_save(args.report/"promoted_rows.csv",detail)
    save(args.report/"training_diagnostic.json",coverage)
    receipt={"plan_sha256":lock,"parameters":count,"rank":RANK,"remaining_approximate":len(remain),"promoted_exact":len(rows),
             "unchanged_body_tensors":len(same),"promoted_rows_sha256":sha256(args.report/"promoted_rows.csv"),
             "files":{ARM:{name:hash_weight(path/name)for name in (*FILES,"vocabulary.safetensors")}}}
    save(args.report/"construction.json",receipt)
    print("Target-aware allocation native physical",receipt,flush=True)
    return receipt


def rebuild_previous_language(plan,tok):
    root=read(Path(plan["manifest"]))
    lines=defaultdict(dict)
    for file in root["raw_future_evaluation_only"]:
        data=read(file["path"])
        lines[file["pair"]].update({r["row_idx"]:r["row"]["translation"]for r in data["rows"]})
    out={}
    for lang,v in plan["languages"].items():
        out[lang]=[]
        for row in v["records"]:
            text="\n".join(lines[v["language_pair"]][i][lang].strip()
                           for i in row["source_row_indices"])
            ids=tok.encode(text,add_special_tokens=False).ids[:512]
            if token_hash(ids)!=row["token_sha256"]:
                raise ValueError("Earlier fixed language corpus changed")
            out[lang].append((row["id"],ids))
    return out


def confirm(args,p,fresh,languages):
    output=args.report/"confirmation"
    output.mkdir(exist_ok=True)
    with (FIRST_REPAIR/"confirmation/per_document.csv").open()as file:
        stored=defaultdict(list)
        for r in csv.DictReader(file):
            if r["cohort"]!="new_c4":
                stored[r["cohort"]].append(r)
    base=Path(p["source_rank128"]["path"])
    tok=Tokenizer.from_file(str(base/"tokenizer.json"))
    other=rebuild_previous_language(p["previous_independent_language"],tok)
    old=fixed_inputs(p["factorial_inputs"])
    old.pop("blind_c4")
    test={"now_c4":list(batches([s for name,ids in fresh for s in wiki_windows(name,ids,WINDOW)],
                                 SETTINGS["tokens_per_batch"]))}
    test.update({f"now_{key}":list(batches([s for name,ids in spans for s in wiki_windows(name,ids,512)],SETTINGS["tokens_per_batch"]))
                 for key,spans in languages.items()})
    archive={f"old_{key}":spans for key,spans in old.items()}
    archive.update({f"new_{key}":list(batches([s for name,ids in spans for s in wiki_windows(name,ids,512)],SETTINGS["tokens_per_batch"]))
                    for key,spans in other.items()})
    archive["old_known_hard_c4"]=list(batches(list(baseline_inputs({**p,"checkpoints":{SOURCE_TOKENIZER:{"path":str(base)}}})),
                                              SETTINGS["tokens_per_batch"]))
    hash_=sha256(args.report/"plan.json")
    scores={}
    for role in (TEACHER,STRONG,OLD,ARM):
        path=args.work/f"{role}_confirm.json"
        if path.is_file():
            value=read(path)
            if value["plan_sha256"]!=hash_:
                raise ValueError("Stale paired cohort score cache")
            scores[role]=value["scores"]
            continue
        net=load_checkpoint(Path(p["source"]),args.device)if role==TEACHER else model_for(args,role)
        scores[role]={}
        for cohort,rows in ({**test,**archive}if role==ARM else test).items():
            scores[role][cohort]=score_task(net,rows,SETTINGS["logits_chunk"],True)
            print("Target allocation score",role,cohort,len(scores[role][cohort]),flush=True)
        save(path,{"plan_sha256":hash_,"scores":scores[role]})
        del net
        gc.collect()
        torch.cuda.empty_cache()
    raw,summary=[],[]
    for name,obs in scores[ARM].items():
        roles=(TEACHER,STRONG,OLD)
        backups=({r:scores[r][name]for r in roles}if name in test else
                 {r:[{"id":x["id"],"tokens":int(x["tokens"]),"nll":float(x["candidate_nll"if r==OLD else f"{r}_nll"])}
                    for x in stored[name]]for r in roles})
        for r,ref in backups.items():
            check_rows(obs,ref)
            ppl,d,lo,hi=relative(obs,ref)
            summary.append({"cohort":name,"reference":r,"documents":len(obs),"ppl":ppl,"relative_percent":d,"lower":lo,"upper":hi})
        raw.extend({"cohort":name,"id":row["id"],"tokens":row["tokens"],"candidate_nll":row["nll"],
                   **{f"{r}_nll":values[i]["nll"]for r,values in backups.items()}}for i,row in enumerate(obs))
    csv_save(output/"summary.csv",summary)
    csv_save(output/"per_document.csv",raw)
    upper={(r["cohort"],r["reference"]):r["upper"]for r in summary}
    gates={"new_c4_teacher":upper[("now_c4",TEACHER)]<=2,
           "each_fresh_language_teacher":all(upper[(f"now_{n}",TEACHER)]<=2 for n in languages),
           "difficult_c4_teacher":upper[("old_known_hard_c4",TEACHER)]<=2,
           "previous_two_language_gates":all(upper[(f"{prefix}_{n}",TEACHER)]<=2 for prefix in ("old","new")for n in languages)}
    save(output/"decisions.json",{**gates,"formal_original_open":all(gates.values()),
                                  "summary_sha256":sha256(output/"summary.csv")})
    print("Target allocation strict gates",gates,flush=True)
    return all(gates.values())


def run(args):
    args.report.mkdir(exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    p,train,fresh,lang=freeze(args)
    lock=args.report/"plan.json"
    if lock.exists()and read(lock)!=p:
        raise ValueError("Changed the corpus-independent exact-row allocation")
    if not lock.exists():
        save(lock,p)
    if args.action=="freeze":
        return
    for arm,meta in p["controls"].items():
        check_files(Path(meta["path"]),meta["files"])
        install_link(args.work/arm,Path(meta["path"]))
    marker=args.report/"construction.json"
    proof=read(marker)if marker.exists()else build(args,p,train)
    if proof["plan_sha256"]!=sha256(lock):
        raise ValueError("The exact physical model does not match the fixed allocation")
    check_files(args.work/ARM,proof["files"][ARM])
    if confirm(args,p,fresh,lang):
        formal(args,{**p,"old_language":p["original_rank512_raw_scores"]},proof,[ARM])


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    cli.add_argument("--report",type=Path,default=REPORT)
    cli.add_argument("--work",type=Path,default=WORK)
    run(cli.parse_args())
