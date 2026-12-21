"""Fit one parameter-matched vocabulary with shared and path-specific directions."""

import argparse
import csv
import gc
import json
import math
import shutil
from collections import defaultdict
from hashlib import sha256 as digest
from pathlib import Path
from unittest.mock import patch

import torch
from compression_nll import load_checkpoint
from eval_qwen15b_retied_tail_followup import baseline_inputs
from report_query_frontier import relative,save as csv_save
from safetensors import safe_open
from safetensors.torch import save_file
from score_qwen15b_asymmetric_vocabulary import OLMO,PCA,REPORT as ASYMMETRIC,fresh_c4
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_late_ffn_exchange import ARM as STRONG,REPORT as LATE
from score_qwen15b_multilingual_ffn import SETTINGS,check_rows,formal
from score_qwen15b_rank128_refit import MORE_OLMO,REPORT as R128
from score_qwen15b_rank128_script_repair import ARM as OLD, PAIRS, REPORT as FIRST, known_lines,normalize
from score_qwen15b_rank128_target_allocation import ARM as ALLOC,REPORT as ALLOCATION
from score_qwen15b_rank512_fisher import REPORT as FISHER,check_files,install_link
from score_qwen15b_rank512_target_pca import CAUSAL,EXACT,EXCHANGE,PRIOR,SIZE,TEACHER,WINDOW,old_training
from score_qwen15b_retied_output_tail import ARM as TOKENIZER_ROLE,RADIUS,REPORT as RETIED
from score_qwen15b_vocab_subspace import ASSETS,EMBED,FILES,hash_weight,model_for,read,token_hash
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches,score_task,wiki_windows
from drydistill.qwen_vocab_direction_split import restore_direction_split

REPORT=PRIOR.parent/"qwen15b_split_tail_directions"
WORK=Path("/tmp/dry_disutil_20261218/qwen15b_split_tail_directions")
ARM="shared96_input8_output24"
COUNT=1497373952
LAYOUT={"input":8,"shared":96,"output":24}
WIDTH,ROWS,FRESH_DOCS=1536,25170,72


def archived_lines(path,records,is_latest):
    manifest=read(path)
    rows=manifest["files"]if is_latest else manifest["raw_future_evaluation_only"]
    out=defaultdict(dict)
    for entry in rows:
        if is_latest and entry["use"]!=records:
            continue
        file=Path(entry.get("file",entry.get("path")))
        if sha256(file)!=entry["sha256"]:
            raise ValueError("Changed the fixed public OPUS source")
        for r in read(file)["rows"]:
            idx=r["row_idx"]
            if idx in out[entry["pair"]]:
                raise ValueError("Duplicated original raw source index")
            out[entry["pair"]][idx]=r["row"]["translation"]
    return out


def frozen_training(archive,tok,base_windows):
    f=Path(archive["fresh_language"]["official_manifest"])
    originals=archived_lines(f,"fit_only",True)
    fit_notes=archive["fit_only_opus_and_web"]["records"]
    fitting={"web":base_windows["web"][:4]}
    denied=set()
    for lang in ("ar","ru","zh"):
        docs=[]
        for evidence in fit_notes[lang]["records"]:
            texts=[originals[PAIRS[lang]][i][lang].strip()for i in evidence["source_rows"]]
            ids=tok.encode("\n".join(texts),add_special_tokens=False).ids[:evidence["context_positions"]]
            if token_hash(ids)!=evidence["token_sha256"]:
                raise ValueError("Changed previously frozen training input words")
            docs.append(ids)
            denied.update(normalize(t)for t in texts)
        fitting[lang]=docs
    if sum(len(row)for rows in fitting.values()for row in rows)!=20480:
        raise ValueError("Unexpected number of replayed training positions")
    for row in fitting["web"]:
        denied.update(normalize(t)for t in tok.decode(row,skip_special_tokens=False).splitlines())
    return fitting,denied


def previous_eval(plan,tok,latest):
    manifest=Path(plan["official_manifest"]if latest else plan["manifest"])
    raw=archived_lines(manifest,"independent_evaluation",latest)
    groups=plan["records"]if latest else plan["languages"]
    sets={}
    hashed=set()
    excluded_by_pair=defaultdict(set)
    for lang,info in groups.items():
        selected=[]
        for row in info["documents"]if latest else info["records"]:
            ids=row["official_source_row_ids"]if latest else row["source_row_indices"]
            lines=[raw[PAIRS[lang]][i][lang].strip()for i in ids]
            tokens=tok.encode("\n".join(lines),add_special_tokens=False).ids[:512]
            if token_hash(tokens)!=row["token_sha256"]:
                raise ValueError("Changed a previously frozen same-document language check")
            selected.append((row["id"],tokens))
            hashed.update(normalize(line)for line in lines)
            excluded_by_pair[PAIRS[lang]].update(ids)
        sets[lang]=selected
    return sets,hashed,excluded_by_pair


def language_data(previous,first,tok,training,data_refs):
    latest,latest_excluded,used_ids=previous_eval(previous["fresh_language"],tok,True)
    older,older_excluded,_=previous_eval(first["fresh_languages"],tok,False)
    fitting,fit_excluded=frozen_training(previous,tok,training)
    local,local_files=known_lines(training,tok)
    excluded=local|latest_excluded|older_excluded|fit_excluded
    # Prevent translation-pair source reuse as well as same-language line reuse.
    manifest=Path(previous["fresh_language"]["official_manifest"])
    pool=archived_lines(manifest,"independent_evaluation",True)
    manifest_body=read(manifest)
    refs=local_files+[manifest,Path(first["fresh_languages"]["manifest"])]+[
        Path(x["file"])for x in manifest_body["files"]]+[
        Path(x["path"])for x in read(Path(first["fresh_languages"]["manifest"]))["raw_future_evaluation_only"]]
    data_refs.extend(refs)
    notes,spans={},{}
    all_lines=set()
    for lang,pair in PAIRS.items():
        seen=set(excluded)
        examples,trial,group=[],[],[]
        skips=0
        order=sorted(pool[pair],key=lambda i:digest(f"qwen-split-directions-fresh-{pair}/{i}".encode()).digest())
        for i in order:
            text=pool[pair][i][lang].strip()
            norm=normalize(text)
            if i in used_ids[pair] or len(norm)<8 or norm in seen:
                skips+=1
                continue
            seen.add(norm)
            group.append((i,text,norm))
            if len(group)!=4:
                continue
            ids=tok.encode("\n".join(x[1]for x in group),add_special_tokens=False).ids[:512]
            if len(ids)>=32:
                name=f"direction-split-opus-{lang}-{len(examples):03d}"
                trial.append((name,ids))
                examples.append({"name":name,"source_rows":[r[0]for r in group],"targets":len(ids)-1,
                                 "token_sha256":token_hash(ids),"norm_sentence_sha256":[digest(x[2].encode()).hexdigest()for x in group]})
                all_lines.update(x[2]for x in group)
            group=[]
            if len(examples)==FRESH_DOCS:
                break
        if len(examples)!=FRESH_DOCS:
            raise ValueError(f"Unseen remaining distinct fixed corpus has only {len(examples)} documents for {lang}")
        notes[lang]={"rows":examples,"filtered_prior_or_short":skips}
        spans[lang]=trial
    if all_lines&excluded:
        raise ValueError("Fit or prior evaluation sentence leaked into the newest multilingual holdout")
    return fitting,spans,latest,older,{"languages":notes,"exact_normalized_fit_and_prior_disjoint":True,
                                    "blocked_sentences":len(excluded),"new_distinct_sentences":len(all_lines)}


def freeze(args):
    source=read(FIRST/"plan.json")
    prior=read(ALLOCATION/"plan.json")
    retied=read(RETIED/"plan.json")
    fisher=read(FISHER/"plan.json")
    low=read(R128/"plan.json")
    late=read(LATE/"plan.json")
    asym,web,causal,pca=(read(path/"plan.json")for path in (ASYMMETRIC,EXCHANGE,CAUSAL,PCA))
    input_path=Path(source["work"])/OLD
    input_receipt=read(FIRST/"construction.json")
    tokenizer=Tokenizer.from_file(str(input_path/"tokenizer.json"))
    old=old_training(web,tokenizer)
    refs=[Path(__file__),Path("src/drydistill/qwen_vocab_direction_split.py"),
          *[x/"plan.json"for x in (FIRST,ALLOCATION,LATE,R128,RETIED,FISHER,PCA,CAUSAL,EXCHANGE,ASYMMETRIC,OLMO,RADIUS,*MORE_OLMO)],
          ALLOCATION/"confirmation/per_document.csv",ALLOCATION/"confirmation/decisions.json",
          ALLOCATION/"construction.json",FIRST/"construction.json",LATE/"construction.json",
          EXACT/"construction.json",FIRST/"original_utility_supplement/general_quality/quality_gate_decisions.json",
          Path("scripts/score_qwen15b_rank128_script_repair.py"),Path("scripts/score_qwen15b_asymmetric_vocabulary.py"),
          Path("scripts/eval_qwen15b_retied_tail_followup.py"),Path("scripts/score_qwen15b_multilingual_ffn.py"),
          Path("src/drydistill/qwen_vocab_subspace.py"),Path("src/drydistill/eval_score.py"),
          Path("scripts/report_query_frontier.py")]
    train,fresh_lang,latest_lang,older_lang,letters=language_data(prior,source,tokenizer,old,refs)
    excluded=fisher["fresh_c4"]["records"]+retied["fresh_c4"]["records"]+late["fresh_c4"]["records"]
    excluded+=low["fresh_c4"]["records"]+source["fresh_c4"]["records"]+prior["fresh_c4"]["records"]+asym["fresh_c4"]["records"]
    excluded+=[item for x in (RADIUS,*MORE_OLMO)for item in read(x/"plan.json")["fresh"]["records"]]
    blind,new_c4=fresh_c4({**fisher,"fresh_c4":{"records":excluded}},pca,web,causal,tokenizer)
    for row in blind["records"]:
        row["id"]=row["id"].replace("asymmetric","direction-split")
    new_c4=[(n.replace("asymmetric","direction-split"),ids)for n,ids in new_c4]
    plan={**{k:source[k]for k in ("source","source_sha256","teacher_parameters","exact_prototypes",
                                  "exact_prototypes_files","factorial_inputs","comparison_cache","original_rank512_raw_scores")},
          "device":args.device,"work":str(args.work),"parameters":{ARM:COUNT,OLD:COUNT,ALLOC:COUNT,
                STRONG:read(LATE/"construction.json")["parameters"]},
          "checks":{OLD:{"path":str(input_path),"files":input_receipt["files"][OLD]},
                    ALLOC:{"path":str(Path(prior["work"])/ALLOC),"files":read(ALLOCATION/"construction.json")["files"][ALLOC]},
                    STRONG:{"path":source["checkpoints"][STRONG]["path"],"files":source["checkpoints"][STRONG]["files"]}},
          "fresh_c4":blind,"fresh_language":letters,"old_hard_C4":source["old_hard_C4"],
          "layout":LAYOUT,"input_rank":104,"output_rank":120,"tail_rows":ROWS,"retied_exact_union":"unchanged first 400",
          "training":{"new_text_positions":0,"replayed":{k:sum(map(len,v))for k,v in train.items()},"domain_weights":.25,
                      "source_sha256":sha256(ALLOCATION/"plan.json"),"train_context_token_sha256":{k:[token_hash(row)for row in v]for k,v in train.items()}},
          "objective":"On the same frozen rank128 source hidden states, compute exact-head teacher mass p, true target frequency t "
                "and true input frequency f on fixed low-rank aliases. W_in=1+sqrt(V*f), W_out=1+sqrt(V*(p+t)). "
                "Normalize hidden Gram G to unit average diagonal, H_out=.5G+.5I and H_shared=.5H_out+.5I, shared row "
                "weights mean(W_in,W_out). Fit shared96 weighted PCA, write it BF16, and from the same remaining exact-row "
                "residual fit input-only8 with W_in and identity, output-only24 with W_out and H_out. Implicit input uses "
                "first 104 physical directions, output uses last 120. Each fit is one closed form with direction scaling before BF16. "
                "No rank change in physical factors, no exact-row reassignment or FFN write changes.",
          "gates":{"fresh_c4_teacher_upper_pct":2,"fresh_each_language_teacher_upper_pct":2,"known_hard_c4_teacher_upper_pct":2,
                   "previous_exposure_sensitive_language_teachers_upper_pct":2,"all_before_original_utility":True},
          "reference_sha256":{str(f):sha256(f)for f in refs}}
    return plan,train,new_c4,fresh_lang,latest_lang,older_lang


def load(args,role):
    path=args.work/role
    if role==ARM:
        return restore_direction_split(load_checkpoint(path,args.device),path)
    return model_for(args,role)


@torch.inference_mode()
def spectral_fit(problem,row_weights,metric,rank):
    lower=torch.linalg.cholesky(metric)
    x=problem@lower
    z=row_weights.sqrt()[:,None]*x
    _,directions=torch.linalg.eigh(z.T@z)
    vectors=directions[:,-rank:].contiguous()
    c=x@vectors
    b=torch.linalg.solve_triangular(lower.T,vectors,upper=True).T.contiguous()
    ratio=(b.square().mean(1).sqrt()/c.square().mean(0).sqrt()).sqrt()
    return (c*ratio).to(torch.bfloat16),(b/ratio[:,None]).to(torch.bfloat16)


@torch.inference_mode()
def build(args,plan,training):
    device=args.device
    prior=Path(plan["checks"][OLD]["path"])
    teacher=Path(plan["source"])
    exact=Path(plan["exact_prototypes"])
    check_files(teacher,plan["source_sha256"])
    check_files(exact,plan["exact_prototypes_files"])
    old_model=load(args,OLD)
    head=old_model.lm_head
    info=read(prior/"mapping.json")
    if (head.basis.shape!=(128,WIDTH) or head.coefficients.shape!=(ROWS,128)
        or len(info["script_exact_restored_same_old_rank128_rows"])!=400):
        raise ValueError("Wrong physically matched starting entity")
    chosen=torch.tensor(info["subspace_original_physical_ids"],device=device)
    alias=torch.tensor(read(exact/"mapping.json")["tail_to_prototype"],device=device)
    count=int(alias.max())+1
    reps=torch.full((count,),SIZE,device=device,dtype=torch.long)
    reps.scatter_reduce_(0,alias,torch.arange(SIZE,device=device),reduce="amin")
    with safe_open(exact/"model.safetensors",framework="pt")as file:
        e=file.get_slice(EMBED)[:].index_select(0,chosen.cpu()).to(device)
    with safe_open(teacher/"model.safetensors",framework="pt")as file:
        dense=file.get_tensor(EMBED).to(device)
    if not e.view(torch.int16).equal(dense[reps[chosen]].view(torch.int16)):
        raise ValueError("Lost the original exact prototype rows")
    gram=torch.zeros(WIDTH,WIDTH,device=device)
    p=torch.zeros(count,device=device)
    t=torch.zeros_like(p)
    f=torch.zeros_like(p)
    is_low=torch.zeros(count,device=device,dtype=torch.bool)
    is_low[chosen]=True
    exposure={}
    for label,docs in training.items():
        size=sum(len(x)-1 for x in docs)
        alpha=.25/size
        n_input,n_target=0,0
        for row in docs:
            ids=torch.tensor(row,device=device)
            h=old_model.model(input_ids=ids[None],use_cache=False).last_hidden_state[0,:-1].contiguous()
            x=h.float()
            gram.addmm_(x.T,x,alpha=alpha)
            probs=linear(h,dense).float().softmax(-1).sum(0)
            p.scatter_add_(0,alias,alpha*probs)
            source,target=alias[ids[:-1]],alias[ids[1:]]
            f+=alpha*torch.bincount(source,minlength=count)
            t+=alpha*torch.bincount(target,minlength=count)
            n_input+=int(is_low[source].sum())
            n_target+=int(is_low[target].sum())
        exposure[label]={"next_token_positions":size,"low_inputs":n_input,"low_targets":n_target}
        print("Direction split training-only",label,exposure[label],flush=True)
    eye=torch.eye(WIDTH,device=device)
    gout=.5*gram/gram.diagonal().mean()+.5*eye
    wsp=.5*gout+.5*eye
    wi=1+(SIZE*f[chosen]).sqrt()
    wo=1+(SIZE*(p[chosen]+t[chosen])).sqrt()
    ws=.5*(wi+wo)
    shared_c,shared_b=spectral_fit(e.float(),ws,wsp,LAYOUT["shared"])
    residual=e.float()-shared_c.float()@shared_b.float()
    input_c,input_b=spectral_fit(residual,wi,eye,LAYOUT["input"])
    output_c,output_b=spectral_fit(residual,wo,gout,LAYOUT["output"])
    coefficient=torch.cat((input_c,shared_c,output_c),dim=1)
    basis=torch.cat((input_b,shared_b,output_b),dim=0)
    rank_i=LAYOUT["input"]+LAYOUT["shared"]
    min_o=LAYOUT["input"]

    def error(c,b,w,g):
        diff=e.float()-c.float()@b.float()
        num=(w*(diff*(diff@g)).sum(1)).sum()
        den=(w*(e.float()*(e.float()@g)).sum(1)).sum()
        return float(num/den)

    audit={"training_exposure":exposure,
           "old_input_error":error(head.coefficients,head.basis,wi,eye),
           "active_split_input_error":error(coefficient[:,:rank_i],basis[:rank_i],wi,eye),
           "old_output_error":error(head.coefficients,head.basis,wo,gout),
           "active_split_output_error":error(coefficient[:,min_o:],basis[min_o:],wo,gout),
           "shared96_input_error":error(shared_c,shared_b,wi,eye),"shared96_output_error":error(shared_c,shared_b,wo,gout)}
    save(args.report/"fit_audit.json",audit)
    model=args.work/ARM
    model.mkdir(exist_ok=True)
    for name in (*ASSETS,"config.json"):
        shutil.copyfile(prior/name,model/name)
    body=model/"model.safetensors"
    install_link(body,prior/"model.safetensors")
    aux=model/"vocabulary.safetensors"
    save_file({"basis":basis.cpu(),"coefficients":coefficient.cpu()},aux,metadata={"format":"pt"})
    lock=sha256(args.report/"plan.json")
    mapping={k:value for k,value in info.items()if k!="rank_direction_interval"}
    save(model/"mapping.json",{**mapping,"factor_fit":ARM,"direction_split":LAYOUT,"plan_sha256":lock})
    with safe_open(body,framework="pt")as body_data:
        actual=sum(math.prod(body_data.get_slice(k).get_shape())for k in body_data.keys())+basis.numel()+coefficient.numel()
    del head,old_model,dense,e
    gc.collect()
    torch.cuda.empty_cache()
    model_loaded=load(args,ARM)
    sample=torch.tensor(training["web"][0][:24],device=device)[None]
    result=model_loaded(input_ids=sample,use_cache=True,logits_to_keep=1).logits
    v,h=model_loaded.get_input_embeddings(),model_loaded.lm_head
    if (actual!=COUNT or sum(p.numel()for p in model_loaded.parameters())!=COUNT or model_loaded.dtype!=torch.bfloat16
            or result.shape!=(1,1,SIZE) or not result.isfinite().all() or v.input_width!=104 or h.output_start!=8
            or any(getattr(v,name)is not getattr(h,name)for name in ("weight","basis","coefficients"))
            or not v.basis.detach().view(torch.int16).equal(basis.view(torch.int16))
            or not v.coefficients.detach().view(torch.int16).equal(coefficient.view(torch.int16))):
        raise ValueError("First native split direction load did not match the exact whole budget")
    del model_loaded,v,h
    gc.collect()
    torch.cuda.empty_cache()
    record={"parameters":actual,"active_input_rank":104,"active_output_rank":120,"physical_rank":128,
            "same_original_body_and_exact_word_file":hash_weight(body),
            "plan_sha256":lock,"fit_audit_sha256":sha256(args.report/"fit_audit.json"),
            "files":{ARM:{file:hash_weight(model/file)for file in (*FILES,"vocabulary.safetensors")}}}
    save(args.report/"construction.json",record)
    print("Split direction native physical",record,audit,flush=True)
    return record


def confirmation(args,p,fresh,languages,latest,older):
    out=args.report/"confirmation"
    out.mkdir(exist_ok=True)
    old={}
    archive=defaultdict(list)
    with (ALLOCATION/"confirmation/per_document.csv").open()as stream:
        for row in csv.DictReader(stream):
            if row["cohort"]!="now_c4":
                archive[row["cohort"]].append(row)
    prep=lambda docs,window:list(batches([s for name,tokens in docs for s in wiki_windows(name,tokens,window)],
                                         SETTINGS["tokens_per_batch"]))
    now={"fresh_c4":prep(fresh,WINDOW),**{f"fresh_{name}":prep(docs,512)for name,docs in languages.items()}}
    old.update({f"now_{name}":prep(docs,512)for name,docs in latest.items()})
    old.update({f"new_{name}":prep(docs,512)for name,docs in older.items()})
    raw=fixed_inputs(p["factorial_inputs"])
    raw.pop("blind_c4")
    old.update({f"old_{name}":items for name,items in raw.items()})
    old["old_known_hard_c4"]=list(batches(list(baseline_inputs({**p,"checkpoints":{
        SOURCE_TOKENIZER:{"path":p["checks"][OLD]["path"]}}})),SETTINGS["tokens_per_batch"]))
    roles=(TEACHER,STRONG,OLD,ALLOC)
    out_scores={}
    fingerprint=sha256(args.report/"plan.json")
    for role in (*roles,ARM):
        cache=args.work/f"{role}_confirm.json"
        if cache.exists():
            obj=read(cache)
            if obj["plan_sha256"]!=fingerprint:
                raise ValueError("A wrong archived score cohort was passed")
            out_scores[role]=obj["cores"]
            continue
        model=load_checkpoint(Path(p["source"]),args.device)if role==TEACHER else load(args,role)
        out_scores[role]={}
        for name,items in ({**now,**old}if role==ARM else now).items():
            out_scores[role][name]=score_task(model,items,SETTINGS["logits_chunk"],True)
            print("Split direction native score",role,name,len(out_scores[role][name]),flush=True)
        save(cache,{"plan_sha256":fingerprint,"cores":out_scores[role]})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    results,details=[],[]
    for name,obs in out_scores[ARM].items():
        refs=({r:out_scores[r][name]for r in roles} if name in now else
              {r:[{"id":s["id"],"tokens":int(s["tokens"]),"nll":float(s["candidate_nll"if r==ALLOC else f"{r}_nll"])}
                  for s in archive[name]]for r in roles})
        for r,compare in refs.items():
            check_rows(obs,compare)
            ppl,d,lo,hi=relative(obs,compare)
            results.append({"cohort":name,"reference":r,"docs":len(obs),"ppl":ppl,
                            "relative_percent":d,"lower":lo,"upper":hi})
        details.extend({"cohort":name,"id":v["id"],"tokens":v["tokens"],"candidate_nll":v["nll"],
                        **{f"{r}_nll":values[i]["nll"]for r,values in refs.items()}}for i,v in enumerate(obs))
    csv_save(out/"summary.csv",results)
    csv_save(out/"per_document.csv",details)
    upper={(r["cohort"],r["reference"]):r["upper"] for r in results}
    gates={"fresh_c4_teacher":upper[("fresh_c4",TEACHER)]<=2,
           "each_fresh_language_teacher":all(upper[(f"fresh_{lang}",TEACHER)]<=2 for lang in languages),
           "old_difficult_c4_teacher":upper[("old_known_hard_c4",TEACHER)]<=2,
           "each_previous_language_group":all(upper[(f"{prefix}_{lang}",TEACHER)]<=2
                                             for prefix in ("now","new","old")for lang in languages)}
    save(out/"decisions.json",{**gates,"formal_original_open":all(gates.values()),"summary_sha256":sha256(out/"summary.csv")})
    print("Split direction strict gates",gates,flush=True)
    return all(gates.values())


def run(args):
    args.report.mkdir(exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    plan,train,c4,fresh,latest,older=freeze(args)
    lock=args.report/"plan.json"
    if lock.exists()and read(lock)!=plan:
        raise ValueError("The single physical split-direction candidate changed")
    if not lock.exists():
        save(lock,plan)
    if args.action=="freeze":
        return
    for role,input_ in plan["checks"].items():
        path=Path(input_["path"])
        check_files(path,input_["files"])
        install_link(args.work/role,path)
    file=args.report/"construction.json"
    record=read(file)if file.exists()else build(args,plan,train)
    if record["plan_sha256"]!=sha256(lock):
        raise ValueError("Changed split direction construction")
    check_files(args.work/ARM,record["files"][ARM])
    if confirmation(args,plan,c4,fresh,latest,older):
        import score_qwen15b_vocab_subspace as score
        with patch.object(score,"model_for",load):
            formal(args,{**plan,"old_language":plan["original_rank512_raw_scores"]},record,[ARM])


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--report",type=Path,default=REPORT)
    cli.add_argument("--work",type=Path,default=WORK)
    cli.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    run(cli.parse_args())
