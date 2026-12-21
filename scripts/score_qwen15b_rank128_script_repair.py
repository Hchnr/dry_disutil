"""Restore 400 train-ranked lexical prototypes at a fixed >=3% reduction."""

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
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from score_qwen15b_asymmetric_vocabulary import OLMO, PCA, REPORT as ASYMMETRIC, fresh_c4
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_late_ffn_exchange import ARM as STRONG, REPORT as LATE
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal
from score_qwen15b_rank128_refit import ARM as BASE, MORE_OLMO, REPORT as R128
from score_qwen15b_rank512_fisher import REPORT as FISHER, check_files, install_link
from score_qwen15b_rank512_target_pca import CAUSAL, EXACT, EXCHANGE, PRIOR, SIZE, TEACHER, WINDOW, old_training
from score_qwen15b_retied_output_tail import ARM as RETIED_ROLE, RADIUS, REPORT as RETIED
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import read_jsonl,sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches,score_task,wiki_windows

REPORT = PRIOR.parent / "qwen15b_rank128_script_repair"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_rank128_script_repair")
ARM = "rank128_lexical_exact_repair"
PARAMETERS, RANK, WIDTH, ROWS = 1497373952,128,1536,25570
QUOTA = {"ar":200,"ru":120,"web":80}
PAIRS = {"en":"ar-en","ar":"ar-en","ru":"en-ru","hi":"en-hi","ja":"en-ja","zh":"en-zh"}
NEW_DOCS = 72
PROTECTED_HISTORY = ("opus100_vocab_eval","opus100_envelope_validation","opus100_context_rebalanced_fresh",
                     "opus100_body_exchange_train","wmt24pp_vocab_eval")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def known_lines(training, tokenizer):
    blocked=set()
    refs=[]
    for folder in PROTECTED_HISTORY:
        root=Path("data")/folder
        for f in sorted(root.glob("*.jsonl")):
            refs.append(f)
            for r in read_jsonl(f):
                blocked.update(normalize(s) for s in r["text"].splitlines() if s.strip())
        if folder=="opus100_body_exchange_train":
            for f in sorted(root.glob("*.json")):
                if f.name=="manifest.json":
                    continue
                refs.append(f)
                blocked.update(normalize(text) for r in read(f)["rows"]
                               for text in r["row"]["translation"].values() if text.strip())
    for docs in training.values():
        for ids in docs:
            text=tokenizer.decode(ids,skip_special_tokens=False)
            blocked.update(normalize(s)for s in text.splitlines()if s.strip())
    return blocked,refs


def new_languages(args,tokenizer,training):
    manifest=args.work/"opus_raw/manifest.json"
    archive=read(manifest)
    if archive["revision"]!="805090dc28bf78897da9641cdf08b61287580df9" or archive["official_split"]!="train":
        raise ValueError("Expected official revision and separately allocated unused source rows")
    blocked,refs=known_lines(training,tokenizer)
    refs.append(manifest)
    pools=defaultdict(list)
    for row in archive["raw_future_evaluation_only"]:
        f=Path(row["path"])
        if sha256(f)!=row["sha256"]:
            raise ValueError("The public fresh language source bytes changed")
        refs.append(f)
        pools[row["pair"]].extend(read(f)["rows"])
    notes,spans={},{}
    for lang,pair in PAIRS.items():
        rows=sorted(pools[pair],key=lambda r:digest(f"qwen-rank128-repair-opus-{pair}/{r['row_idx']}".encode()).digest())
        batch,selected,windows=[],[],[]
        used=set(blocked)
        skips=0
        for raw in rows:
            line=raw["row"]["translation"][lang].strip()
            canonical=normalize(line)
            if len(canonical)<8 or canonical in used:
                skips+=1
                continue
            used.add(canonical)
            batch.append((raw["row_idx"],line,canonical))
            if len(batch)!=4:
                continue
            text="\n".join(v[1]for v in batch)
            tokens=tokenizer.encode(text,add_special_tokens=False).ids[:512]
            if len(tokens)>=32:
                name=f"opus-holdout-{lang}-{len(selected):03d}"
                selected.append({"id":name,"source_row_indices":[x[0]for x in batch],"tokens":len(tokens)-1,
                                 "token_sha256":token_hash(tokens),
                                 "normalized_line_sha256":[digest(x[2].encode()).hexdigest()for x in batch]})
                windows.append((name,tokens))
            batch=[]
            if len(windows)==NEW_DOCS:
                break
        if len(windows)!=NEW_DOCS:
            raise ValueError(f"Only {len(windows)} disjoint documents available for {lang}, rejected {skips} old/short lines")
        notes[lang]={"language_pair":pair,"records":selected,"excluded_duplicate_or_short_before_limit":skips}
        spans[lang]=windows
    return {"manifest":str(manifest),"previous_line_count":len(blocked),"languages":notes,
            "stable_rule":"fixed 14 public unused 100-row windows per pair, source-row hash order, groups of four lines, same raw held-out rows; "
                "remove all known earlier OPUS/WMT, training lines and within-language duplicates before scores"},spans,refs


def freeze(args):
    low=read(R128/"plan.json")
    late=read(LATE/"plan.json")
    retied=read(RETIED/"plan.json")
    asym=read(ASYMMETRIC/"plan.json")
    fisher=read(FISHER/"plan.json")
    web,causal,pca=(read(p/"plan.json")for p in (EXCHANGE,CAUSAL,PCA))
    previous=read(R128/"construction.json")
    b=Path(low["work"])/BASE
    tok=Tokenizer.from_file(str(b/"tokenizer.json"))
    train=old_training(web,tok)
    if any(token_hash(v)!=low["training_only"][k]["token_sha256"]for k,v in train.items()):
        raise ValueError("The train-only rank128 recipe changed")
    lang,lang_docs,source_files=new_languages(args,tok,train)
    history=fisher["fresh_c4"]["records"]+asym["fresh_c4"]["records"]+retied["fresh_c4"]["records"]
    history+=late["fresh_c4"]["records"]+low["fresh_c4"]["records"]
    history+=[row for path in (RADIUS,*MORE_OLMO)for row in read(path/"plan.json")["fresh"]["records"]]
    blind,windows=fresh_c4({**fisher,"fresh_c4":{"records":history}},pca,web,causal,tok)
    for row in blind["records"]:
        row["id"]=row["id"].replace("asymmetric","rank128-script-repair")
    windows=[(key.replace("asymmetric","rank128-script-repair"),ids)for key,ids in windows]
    refs=[Path(__file__),Path("scripts/fetch_qwen15b_rank128_fresh_opus.py"),
          *[r/"plan.json"for r in (R128,LATE,RETIED,ASYMMETRIC,FISHER,PCA,EXCHANGE,CAUSAL,RADIUS,OLMO,*MORE_OLMO)],
          R128/"construction.json",R128/"confirmation/per_document.csv",R128/"confirmation/decisions.json",
          LATE/"construction.json",EXACT/"construction.json",Path("scripts/eval_qwen15b_retied_tail_followup.py"),
          Path("scripts/score_qwen15b_asymmetric_vocabulary.py"),Path("scripts/score_qwen15b_multilingual_ffn.py"),
          Path("src/drydistill/eval_score.py"),Path("src/drydistill/qwen_vocab_subspace.py"),
          Path("scripts/report_query_frontier.py"),*source_files]
    return {**{k:low[k]for k in ("source","source_sha256","teacher_parameters","weights_for_domain","training_only",
                    "factorial_inputs","comparison_cache","original_rank512_raw_scores","exact_prototypes",
                    "exact_prototypes_files","old_hard_C4")},
            "device":args.device,"work":str(args.work),"parameters":{ARM:PARAMETERS,BASE:previous["parameters"],
                                                                      STRONG:read(LATE/"construction.json")["parameters"]},
            "checkpoints":{BASE:{"path":str(b),"files":previous["files"][BASE]},
                           STRONG:{"path":low["control_path"],"files":low["control_files"]}},
            "rank":RANK,"raw_head_rank_residual_rows":ROWS,"preserve_exact_old_rows":True,
            "physical_increase_for_exact_rows":sum(QUOTA.values())*(WIDTH-RANK),"script_quotas":QUOTA,
            "objective":"Restore the top 200 Arabic-script, 120 Cyrillic-script, 80 other prototypes. "
                "Eligibility via any original logical alias decoded script; Arabic takes precedence on mixed script. "
                "By group, 0.75 percentile rank of mean full-teacher conditional probability times "
                "square teacher-vs-rank128 logit error on unchanged native hidden from original 2 Arabic/2 Russian/8 Web windows "
                "respectively, plus 0.25 percentile rank of exact teacher BF16 row residual squared norm. "
                "Ranking reads no evaluation token IDs or outcomes. Exact BF16 row shared, drop its 128 coefficients. "
                "FFN and all previously exact/remaining factored weights are fixed.",
            "new_training_text_positions":0,"from_existing_train_replay_positions":5120,
            "fresh_c4":blind,"fresh_languages":lang,"gates":{"fresh_c4_teacher_upper_pct":2,"all_six_fresh_teacher_upper_pct":2,
                 "old_hard_and_old_languages":"scored as fixed diagnostics; any teacher upper>2 precludes broad formal advancement"},
            "reference_sha256":{str(p):sha256(p)for p in refs}},train,windows,lang_docs


def class_members(tok,info):
    offset=info["physical_size"]
    kind=["web"]*ROWS
    for i,k in enumerate(info["tail_to_prototype"]):
        if k<offset:
            continue
        j=k-offset
        names=[unicodedata.name(c,"")for c in tok.decode([i],skip_special_tokens=False)]
        if any("ARABIC" in n for n in names):
            kind[j]="ar"
        elif kind[j]!="ar" and any("CYRILLIC" in n for n in names):
            kind[j]="ru"
    return kind


@torch.inference_mode()
def build(args,plan,training):
    prior=Path(plan["checkpoints"][BASE]["path"])
    source=Path(plan["source"])
    exact=Path(plan["exact_prototypes"])
    check_files(source,plan["source_sha256"])
    check_files(exact,plan["exact_prototypes_files"])
    base=model_for(args,BASE)
    device=args.device
    head=base.lm_head
    info=read(prior/"mapping.json")
    tokenizer=Tokenizer.from_file(str(prior/"tokenizer.json"))
    classes=class_members(tokenizer,info)
    original_indices=torch.tensor(info["subspace_original_physical_ids"],device=device)
    full=Path(plan["exact_prototypes"])
    aliases=torch.tensor(read(full/"mapping.json")["tail_to_prototype"],device=device)
    first=torch.full((int(aliases.max())+1,),SIZE,device=device,dtype=torch.long)
    first.scatter_reduce_(0,aliases,torch.arange(SIZE,device=device),reduce="amin")
    first=first[original_indices]
    counts=torch.bincount(head.logical_rows,minlength=head.weight.size(0)+ROWS).float()[head.weight.size(0):]
    with safe_open(source/"model.safetensors",framework="pt")as sf:
        teacher=sf.get_tensor(EMBED).to(device)
    with safe_open(exact/"model.safetensors",framework="pt")as sf:
        exact_rows=sf.get_slice(EMBED)[:].index_select(0,original_indices.cpu()).to(device)
    if not exact_rows.view(torch.int16).equal(teacher[first].view(torch.int16)):
        raise ValueError("Logical-to-exact teacher prototype mapping changed")
    if head.basis.shape!=(RANK,WIDTH) or head.coefficients.shape!=(ROWS,RANK):
        raise ValueError("Non frozen rank128 topology")
    residual=(exact_rows.float()-head.coefficients.float()@head.basis.float()).square().sum(1)
    scores={}
    for domain in QUOTA:
        n=sum(len(x)-1 for x in training[domain])
        score=torch.zeros(ROWS,device=device,dtype=torch.float64)
        for row in training[domain]:
            ids=torch.tensor(row,device=device)[None]
            hidden=base.model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1].contiguous()
            logits=linear(hidden,teacher).float()
            source_logits=logits.index_select(1,first)
            p=(source_logits-logits.logsumexp(1,keepdim=True)).exp()*counts
            observed=linear(linear(hidden,head.basis),head.coefficients).float()
            score+=(p*(source_logits-observed).square()).sum(0,dtype=torch.float64)/n
        scores[domain]=score
        print("Lexical exact repair training-only",domain,n,flush=True)
    decisions=[]
    picks=[]
    for group,quota in QUOTA.items():
        indices=torch.tensor([i for i,k in enumerate(classes) if k==group],device=device)
        history=scores[group][indices]
        hot=history.argsort(stable=True).argsort().double()/(len(indices)-1)
        cold=residual[indices].argsort(stable=True).argsort().double()/(len(indices)-1)
        priority=.75*hot+.25*cold
        order=priority.argsort(descending=True,stable=True)[:quota]
        chosen=indices[order]
        picks.append(chosen.cpu())
        decisions+= [{"group":group,"eligible":len(indices),"position":pos+1,"low_row_index":int(chosen[pos]),
                      "old_prototype_id":int(original_indices[chosen[pos]]),"representative_logical_id":int(first[chosen[pos]]),
                      "train_teacher_probability_logit_residual_sq":float(history[x]),"static_weight_residual_sq":float(residual[chosen[pos]]),
                      "blended_rank":float(priority[x])}for pos,x in enumerate(order.cpu().tolist())]
    picked=torch.cat(picks).sort().values
    selected=torch.zeros(ROWS,dtype=torch.bool)
    selected[picked]=True
    retained=(~selected).nonzero().flatten()
    precise=exact_rows.index_select(0,picked.to(device)).cpu()
    table=info["physical_size"]
    new_table=table+len(picked)
    route=torch.arange(table+ROWS)
    route[table+picked]=torch.arange(table,new_table)
    route[table+retained]=torch.arange(new_table,new_table+len(retained))
    logical=route[torch.tensor(info["tail_to_prototype"])]
    if len(logical.unique())!=new_table+len(retained) or len(picked)!=400:
        raise ValueError("Script budget or exact alias representation changed")
    c=head.coefficients.detach().cpu().index_select(0,retained)
    basis=head.basis.detach().cpu()
    del base,head,teacher,logits,exact_rows
    gc.collect()
    torch.cuda.empty_cache()
    structure=load_file(prior/"model.safetensors")
    structure[EMBED]=torch.cat((structure[EMBED],precise),dim=0)
    count=sum(v.numel()for v in structure.values())+c.numel()+basis.numel()
    if count!=PARAMETERS or count>=.97*plan["teacher_parameters"]:
        raise ValueError("Physical exact promotion deviated from the locked >=3% cut")
    path=args.work/ARM
    path.mkdir(exist_ok=True)
    for name in ASSETS:
        shutil.copyfile(prior/name,path/name)
    save(path/"config.json",{**read(prior/"config.json"),"vocab_size":new_table})
    save_file(structure,path/"model.partial",metadata={"format":"pt"})
    (path/"model.partial").replace(path/"model.safetensors")
    save_file({"coefficients":c,"basis":basis},path/"vocabulary.safetensors",metadata={"format":"pt"})
    lock=sha256(args.report/"plan.json")
    save(path/"mapping.json",{**info,"factor_fit":ARM,"subspace_rows":len(retained),"parameters":count,"physical_size":new_table,
                            "tail_to_prototype":logical.tolist(),"plan_sha256":lock,
                            "model_sha256":hash_weight(path/"model.safetensors"),
                            "script_exact_restored_same_old_rank128_rows":picked.tolist(),
                            "subspace_original_physical_ids":[info["subspace_original_physical_ids"][i]for i in retained.tolist()]})
    with safe_open(prior/"model.safetensors",framework="pt")as a,safe_open(path/"model.safetensors",framework="pt")as b:
        unchanged=set(a.keys())-{EMBED}
        if (set(a.keys())!=set(b.keys()) or any(not a.get_tensor(k).view(torch.int16).equal(b.get_tensor(k).view(torch.int16))
                                                for k in unchanged)
            or not a.get_tensor(EMBED).view(torch.int16).equal(b.get_slice(EMBED)[:table].view(torch.int16))):
            raise ValueError("Unpromoted BF16 model body or existing exact vocab changed")
    del structure
    gc.collect()
    torch.cuda.empty_cache()
    native=model_for(args,ARM)
    x=torch.cat((torch.tensor(training["web"][0][:17],device=device),first[picked[:2].to(device)]))[None]
    y=native(input_ids=x,use_cache=True,logits_to_keep=1).logits
    v,h=native.get_input_embeddings(),native.lm_head
    if (native.dtype!=torch.bfloat16 or sum(v.numel()for v in native.parameters())!=PARAMETERS or y.shape!=(1,1,SIZE)
            or not y.isfinite().all() or any(getattr(v,name)is not getattr(h,name)for name in ("weight","basis","coefficients"))
            or not v.logical_rows.cpu().equal(logical) or not v.weight[table:].cpu().view(torch.int16).equal(precise.view(torch.int16))
            or not v.coefficients.detach().cpu().view(torch.int16).equal(c.view(torch.int16))
            or not v.basis.detach().cpu().view(torch.int16).equal(basis.view(torch.int16))):
        raise ValueError("The actual full-logit native artifact does not correspond to rank128 exact promotion")
    del native,v,h
    gc.collect()
    torch.cuda.empty_cache()
    csv_save(args.report/"protected_rows.csv",decisions)
    receipt={"parameters":count,"rank":RANK,"restored_exact_rows":len(picked),"non_vocab_tensors_bitwise":len(unchanged),
             "remaining_approx_prototypes":len(retained),"plan_sha256":lock,
             "protected_rows_sha256":sha256(args.report/"protected_rows.csv"),
             "files":{ARM:{name:hash_weight(path/name)for name in (*FILES,"vocabulary.safetensors")}}}
    save(args.report/"construction.json",receipt)
    print("Lexical repair physical",receipt,flush=True)
    return receipt


def confirm(args,p,windows,lang):
    out=args.report/"confirmation"
    out.mkdir(exist_ok=True)
    archive=defaultdict(list)
    with (R128/"confirmation/per_document.csv").open()as f:
        for r in csv.DictReader(f):
            if r["cohort"]!="fresh_c4":
                archive[f'old_{r["cohort"]}'].append(r)
    sets={"new_c4": list(batches([s for k,ids in windows for s in wiki_windows(k,ids,WINDOW)],SETTINGS["tokens_per_batch"]))}
    for k,docs in lang.items():
        sets[f"new_{k}"]=list(batches([s for name,ids in docs for s in wiki_windows(name,ids,512)],SETTINGS["tokens_per_batch"]))
    hard=list(baseline_inputs({**p,"checkpoints":{RETIED_ROLE:{"path":p["checkpoints"][BASE]["path"]}}}))
    old=fixed_inputs(p["factorial_inputs"])
    old.pop("blind_c4")
    old={f"old_{name}":batch for name,batch in old.items()}
    old["old_known_hard_c4"]=list(batches(hard,SETTINGS["tokens_per_batch"]))
    outcomes={}
    lock=sha256(args.report/"plan.json")
    for role in (TEACHER,STRONG,BASE,ARM):
        path=args.work/f"{role}_confirm.json"
        if path.exists():
            cached=read(path)
            if cached["plan_sha256"]!=lock:
                raise ValueError("Unmatched cached evaluation")
            outcomes[role]=cached["scores"]
            continue
        model=load_checkpoint(Path(p["source"]),args.device)if role==TEACHER else model_for(args,role)
        outcomes[role]={}
        group={**sets,**old}if role==ARM else sets
        for name,items in group.items():
            outcomes[role][name]=score_task(model,items,SETTINGS["logits_chunk"],True)
            print("Lexical repair native scores",role,name,len(outcomes[role][name]),flush=True)
        save(path,{"plan_sha256":lock,"scores":outcomes[role]})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary,raw=[],[]
    for name,obs in outcomes[ARM].items():
        if name in sets:
            refs={r:outcomes[r][name]for r in (TEACHER,STRONG,BASE)}
        else:
            refs={r:[{"id":x["id"],"tokens":int(x["tokens"]),"nll":float(
                    x["candidate_nll" if r==BASE else f"{r}_nll"])}for x in archive[name]]for r in(TEACHER,STRONG,BASE)}
        for r,ref in refs.items():
            check_rows(obs,ref)
            ppl,d,lo,hi=relative(obs,ref)
            summary.append({"cohort":name,"reference":r,"documents":len(obs),"ppl":ppl,"relative_percent":d,"lower":lo,"upper":hi})
        raw.extend({"cohort":name,"id":v["id"],"tokens":v["tokens"],"candidate_nll":v["nll"],
                    **{f"{r}_nll":ref[j]["nll"]for r,ref in refs.items()}}for j,v in enumerate(obs))
    csv_save(out/"summary.csv",summary)
    csv_save(out/"per_document.csv",raw)
    ceiling={(r["cohort"],r["reference"]):r["upper"]for r in summary}
    gates={"new_c4_teacher":ceiling[("new_c4",TEACHER)]<=2,
           "each_new_language_teacher":all(ceiling[(f"new_{l}",TEACHER)]<=2 for l in lang),
           "hard_c4_teacher":ceiling[("old_known_hard_c4",TEACHER)]<=2,
           "each_old_language_teacher":all(ceiling[(f"old_{l}",TEACHER)]<=2 for l in lang)}
    save(out/"decisions.json",{**gates,"formal_original_open":all(gates.values()),"summary_sha256":sha256(out/"summary.csv")})
    print("Lexical repair strict gates",gates,flush=True)
    return all(gates.values())


def run(args):
    args.report.mkdir(exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    p,train,fresh,lang=freeze(args)
    lock=args.report/"plan.json"
    if lock.exists() and read(lock)!=p:
        raise ValueError("The one registered lexical repair changed")
    if not lock.exists():
        save(lock,p)
    if args.action=="freeze":
        return
    for arm,row in p["checkpoints"].items():
        link=Path(row["path"])
        check_files(link,row["files"])
        install_link(args.work/arm,link)
    marker=args.report/"construction.json"
    record=read(marker)if marker.exists()else build(args,p,train)
    if record["plan_sha256"]!=sha256(lock):
        raise ValueError("Wrong physical lexical repair receipt")
    check_files(args.work/ARM,record["files"][ARM])
    if confirm(args,p,fresh,lang):
        formal(args,{**p,"old_language":p["original_rank512_raw_scores"]},record,[ARM])


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--report",type=Path,default=REPORT)
    cli.add_argument("--work",type=Path,default=WORK)
    cli.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    run(cli.parse_args())
