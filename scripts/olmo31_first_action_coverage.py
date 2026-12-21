"""Scan a fresh fixed math cohort for the frozen query edit's Answer phenotype."""

import argparse
import csv
import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from compression_nll import load_checkpoint
from drydistill.generation import prompt
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_execution_delta_restore as evaluation
from scripts import olmo31_first_fork_query_gate as main
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.report_math_code_channel_formal import paired


REPORT = main.REPORT / "coverage"
RAW = main.RAW / "coverage"
PLAN, SELECTED = REPORT / "plan.json", REPORT / "trigger.json"
RUNS = ("code31", "restore", "uniform")
ANSWER, OKAY, MIN_ANSWER = 16533, 33413, 8
SIZE, MAX_MATH500 = 100, 60


def read(path):
    return json.loads(Path(path).read_bytes())


def checked():
    p=read(PLAN)
    for f,d in p["sources"].items():
        verify(Path(f),d)
    return p


def gsm_long():
    with open(pools.prior.TRAIN) as f:
        for i,line in enumerate(f):
            x=json.loads(line)
            answer=x["answer"].rsplit("#### ",1)[-1].strip().replace(",", "")
            if x["answer"].count("<<") >= 4 and re.fullmatch(r"-?\d+",answer):
                yield {"id":f"gsm8k-author-train-{i:04d}","task":"gsm_diag","question":x["question"],"answer":answer}


def freeze():
    if PLAN.exists():
        return checked()
    p=main.checked()
    main_score=main.REPORT/"scores.json"
    outcome=read(main_score)
    verify(main.PLAN,outcome["plan_sha256"])
    prompt_pool, older=pools.banned_rows()
    more=sorted({*REPORTS.glob("*/plan.json"),*REPORTS.glob("*/protocol.json"),*REPORTS.glob("*/*/plan.json"),*REPORTS.glob("*/*/protocol.json")}-{PLAN})
    for f in more:
        prompt_pool.extend(pools.row_fields(read(f)))
    prompt_pool.extend(r["row"]["question"] for r in p["archive_fit_cases"]+p["blind"])
    words={pools.diag.words(x) for x in prompt_pool if x}
    grams=set().union(*(pools.diag.grams(x) for x in words))
    signatures={tuple("<number>" if x.isdecimal() else x for x in w) for w in words}
    tokenizer=Tokenizer.from_file(p["settings"]["tokenizer"])
    math_tokenizer=Tokenizer.from_file(str(evaluation.folder("math31")/"tokenizer.json"))
    if tokenizer.decode([ANSWER])!="Answer" or tokenizer.decode([OKAY])!="Okay":
        raise ValueError("Stock token IDs changed")
    blind=[]
    for name,rows,cap in (("MATH500",evaluation.fresh_math(),MAX_MATH500),("GSM8K-train-4plus",gsm_long(),SIZE)):
        count=0
        for r in sorted(rows,key=lambda q:pools.rank(f"queryedit-coverage-{name}",q)):
            w=pools.diag.words(r["question"])
            shape=tuple("<number>" if y.isdecimal() else y for y in w)
            pieces=pools.diag.grams(w)
            if w in words or shape in signatures or pieces&grams:
                continue
            text,_=prompt(r,p["settings"])
            ids=tokenizer.encode(text,add_special_tokens=False).ids
            if ids!=math_tokenizer.encode(text,add_special_tokens=False).ids or len(ids)>200:
                continue
            blind.append({"row":r,"ids":ids,"limit":1024,"cohort":name})
            words.add(w)
            signatures.add(shape)
            grams.update(pieces)
            count+=1
            if count==cap or len(blind)==SIZE:
                break
        if len(blind)==SIZE:
            break
    if len(blind)!=SIZE:
        raise ValueError(f"Only {len(blind)} verified independent math questions")
    paths=(Path(__file__), main.PLAN, main_score, main.REPORT/"restore.json",main.REPORT/"uniform.json",evaluation.receipt("code31"),
           evaluation.m500.DATA, pools.prior.TRAIN, Path(p["settings"]["tokenizer"]), Path(evaluation.__file__),
           Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/generation.py"),*older,*more)
    config={"sources":{str(y):sha(y) for y in paths},"parameters":p["parameters"],"settings":p["settings"],"bootstrap":p["bootstrap"],
            "blind":blind,"answer_id":ANSWER,"okay_id":OKAY,"trigger_count":MIN_ANSWER,
            "scan":"B1 BF16 stock SDPA first logits, verify native Flash prefill first token on the same B1 inputs; compare original fixed artifacts on all100 inputs. Record top1 and Okay-minus-Answer margins.",
            "conditional":"If at least eight stock Code native B1 Answer starts among these non-overlapping prompts, test all selected cases only with original Code3.1, frozen query edit and original dose-matched control under fixed greed/EOS. Never select based on the candidate outputs, never tune. No task-quality claim on all100."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,config)
    print("coverage frozen",sha(PLAN),{k:sum(x["cohort"]==k for x in blind) for k in ("MATH500","GSM8K-train-4plus")},flush=True)


@torch.inference_mode()
def scan():
    p=checked()
    RAW.mkdir(parents=True,exist_ok=True)
    all_rows={}
    for role in RUNS:
        folder=main.prior.evaluation.folder(role) if role=="code31" else main.CACHE/role
        receipt=evaluation.receipt(role) if role=="code31" else main.REPORT/f"{role}.json"
        if role=="code31":
            model=main.load_path.load(role)
        else:
            verify(folder/"model.safetensors",read(receipt)["weights_sha256"])
            model=load_checkpoint(folder,"cuda:5")
        if sum(q.numel() for q in model.parameters())!=p["parameters"]:
            raise ValueError("Changed native physical parameter count")
        observations=[]
        with olmo_layer_rope(model),decoder_layer_rope():
            decoder=Decoder(model,batch=1,context=256,graph=False) if role=="code31" else None
            for case in p["blind"]:
                ids=torch.tensor([case["ids"]],device=model.device)
                a=model(ids,use_cache=False,logits_to_keep=1).logits[0,0].float()
                v={"id":case["row"]["id"],"top":int(a.argmax()),"okay_minus_answer":float(a[OKAY]-a[ANSWER])}
                if decoder:
                    b=decoder.prefill([case["ids"]],[0])[0].float()
                    v|={"native_flash_top":int(b.argmax()),"native_flash_relative_l2":float((a-b).norm()/a.norm())}
                observations.append(v)
        write_json(RAW/f"scan_{role}.json",{"plan_sha256":sha(PLAN),"receipt_sha256":sha(receipt),"rows":observations})
        all_rows[role]=observations
        del model,decoder
        torch.cuda.empty_cache()
        print(role,"Answer top1",sum(x["top"]==ANSWER for x in observations),flush=True)
    stock=all_rows["code31"]
    ids=[r["id"] for r in stock if r["top"]==ANSWER]
    if any(x["native_flash_relative_l2"]>.06 for x in stock):
        raise ValueError("The stock scan failed the registered native first-token logit preflight")
    ref={"plan_sha256":sha(PLAN),"rows_sha256":{r:sha(RAW/f"scan_{r}.json") for r in RUNS},
         "answer_ids":ids,"qualified_for_conditional_generation":len(ids)>=MIN_ANSWER,
         "flash_top1_matching":sum(x["top"]==x["native_flash_top"] for x in stock),
         "flash_answer_ids":[x["id"] for x in stock if x["native_flash_top"]==ANSWER]}
    write_json(SELECTED,ref)
    with (REPORT/"scan.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["id","cohort","stock_flash_top",*(f"{r}_{k}" for r in RUNS for k in ("top","okay_minus_answer"))])
        for case,*variants in zip(p["blind"],*(all_rows[x] for x in RUNS),strict=True):
            writer.writerow([case["row"]["id"],case["cohort"],variants[0]["native_flash_top"],*(q[k] for q in variants for k in ("top","okay_minus_answer"))])
    rng=np.random.default_rng(p["bootstrap"][1])
    index=rng.integers(SIZE,size=(p["bootstrap"][0],SIZE))
    shifts={}
    for r in RUNS[1:]:
        difference=np.asarray([a["okay_minus_answer"]-b["okay_minus_answer"] for a,b in zip(all_rows[r],stock,strict=True)])
        shifts[r]={"mean_margin_delta":float(difference.mean()),"mean_delta_ci":np.quantile(difference[index].mean(1),[.025,.975]).tolist(),
                   "answer_to_okay":[a["id"] for a,b in zip(stock,all_rows[r],strict=True) if a["top"]==ANSWER and b["top"]==OKAY],
                   "changed_top1":sum(a["top"]!=b["top"] for a,b in zip(stock,all_rows[r],strict=True))}
    direct=np.asarray([a["okay_minus_answer"]-b["okay_minus_answer"] for a,b in zip(all_rows["restore"],all_rows["uniform"],strict=True)])
    shifts["restore_minus_uniform"]={"mean_margin_delta":float(direct.mean()),"mean_delta_ci":np.quantile(direct[index].mean(1),[.025,.975]).tolist(),
        "different_top1":sum(a["top"]!=b["top"] for a,b in zip(all_rows["restore"],all_rows["uniform"],strict=True))}
    write_json(REPORT/"scan.json",{"plan_sha256":sha(PLAN),"trigger_sha256":sha(SELECTED),"scanned":SIZE,"shifts":shifts,
                                  "stock_answer":len(ids),"stock_flash_agreement":ref["flash_top1_matching"],"required_support":MIN_ANSWER})
    print("scan",ref,shifts,flush=True)


def generate(role):
    p=checked()
    ref=read(SELECTED)
    verify(PLAN,ref["plan_sha256"])
    if not ref["qualified_for_conditional_generation"] or len(ref["answer_ids"])<MIN_ANSWER:
        raise ValueError("Frozen minimum Answer-start support not reached")
    p=p|{"blind":[x for x in p["blind"] if x["row"]["id"] in set(ref["answer_ids"])]}
    with patch.multiple(evaluation,LOCK=SELECTED,WORK=RAW,REPORT=main.REPORT,ART=main.CACHE,freeze=lambda:p):
        evaluation.run("blind",role,"cuda:5")


def conditional_score():
    p=checked()
    ref=read(SELECTED)
    verify(PLAN,ref["plan_sha256"])
    ids=ref["answer_ids"]
    with patch.multiple(evaluation,LOCK=SELECTED,WORK=RAW,REPORT=main.REPORT,ART=main.CACHE):
        data={role:evaluation.checked_rows("blind",role) for role in RUNS}
    if any(set(d)!=set(ids) for d in data.values()):
        raise ValueError("Changed the qualified scan subset")
    results={}
    for metric in ("strict_eos","raw"):
        arr=np.asarray([[int(d[k]["finish"]=="eos" and d[k]["explicit_correct"] if metric=="strict_eos" else d[k]["correct"])
                         for k in ids] for d in data.values()])
        a,b=bootstrap({"math":arr},*p["bootstrap"])
        x,y=a["math"],b["math"]
        results[metric]={"correct":dict(zip(RUNS,map(int,arr.sum(1)),strict=True)),"restore_vs_code31":paired(x[1]-x[0],y[1]-y[0]),
                         "restore_vs_uniform":paired(x[1]-x[2],y[1]-y[2])}
    write_json(REPORT/"conditional.json",{"trigger_sha256":sha(SELECTED),"screened":SIZE,"selected":len(ids),"results":results,
              "actual_free_answer_starts":{r:sum(a["generated"][:1]==[ANSWER] for a in d.values()) for r,d in data.items()},
              "raw_sha256":{r:sha(RAW/f"blind_{r}.json") for r in RUNS}})
    print("conditional scores",results,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","scan","generate","conditional_score"))
    parser.add_argument("--role",choices=RUNS)
    args=parser.parse_args()
    if args.action=="generate" and args.role:
        generate(args.role)
    elif args.action!="generate":
        {"freeze":freeze,"scan":scan,"conditional_score":conditional_score}[args.action]()
    else:
        parser.error("generate requires --role")
