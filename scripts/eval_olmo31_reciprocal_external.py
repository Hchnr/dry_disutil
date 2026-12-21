"""Untuned BF16 reciprocal checkpoint on new GSM-Symbolic P1 and original-format HumanEval+."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_donor_formal as donor
from scripts import eval_olmo31_donor_robustness as prior
from scripts import olmo31_first_fork_state_patch as replay
from scripts import olmo31_reciprocal_rope_gains as screen
from scripts import prepare_olmo31_reciprocal_formal as formal
from scripts import recover_olmo31_reciprocal_math_reference as native
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

REPORT=screen.REPORT/"external"
RAW=screen.RAW/"external"
ART=screen.ART/"external"
LOCK=REPORT/"protocol.json"
P1=ART/"gsm-symbolic-p1.jsonl"
P1_SHA="5478fe81b9cdc5d9447514ca68b0dfbb6cb01b7227fefadf143469b103b592ac"
P1_SOURCE=("https://huggingface.co/datasets/apple/GSM-Symbolic/resolve/"
           "93b5b3758d9d9841ffe81d6cd2ae2b030685b078/p1/test.jsonl")
ROLES=("reciprocal","donor_only","code31","math31")
SEED=2026121913
read=screen.read


def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def normalized(text):
    return tuple(re.findall(r"\w+",text.casefold()))


def numbered_signature(tokens):
    return tuple("#" if t.isdecimal() else t for t in tokens)


def checks():
    p=read(LOCK)
    for path,d in p["sources"].items():
        verify(Path(path),d)
    return p


def preference(label, k):
    return hashlib.sha256(f"{SEED}/{label}/{k}".encode()).digest()


def freeze():
    if LOCK.exists():
        return checks()
    verify(P1,P1_SHA)
    verify(prior.SYMBOLIC,prior.SYMBOLIC_SHA)
    verify(prior.PLUS,prior.PLUS_SHA)
    base=read(formal.LOCK)
    checkpoint=read(formal.CHECKPOINT)
    verify(formal.CHECKPOINT,base["candidates"][formal.ROLE]["receipt_sha256"])
    config=base["settings"]["config"]
    tokenizer=Tokenizer.from_file(config["tokenizer"])
    older_lock=read(prior.LOCK)
    canonical_code=prior.REPORT/"canonical_code_audit.json"
    official=read(canonical_code)
    verify(prior.LOCK,official["protocol_sha256"])
    code_release,code_original=prior.code_items()
    code_ids=[i for i in older_lock["code_exact_prompt_ids"] if official["verdicts"][i]=="pass"]
    if len(code_ids)!=158 or any(code_release[i]["prompt"]!=code_original[i]["question"] or
                               code_release[i]["entry_point"]!=code_original[i]["entry"] for i in code_ids):
        raise ValueError("Exact matching and executable upstream reference cohort changed")
    official_questions={normalized(x["question"]) for x in generation.load_rows("gsm8k")}
    main={normalized(json.loads(line)["question"]) for line in prior.SYMBOLIC.read_text().splitlines()}
    historical_fit={normalized(x["row"]["question"]) for x in read(screen.PLAN)["cohort"]}
    excluded=official_questions | main | historical_fit
    shape_main={numbered_signature(x) for x in main | historical_fit}
    samples=[json.loads(line) for line in P1.read_text().splitlines()]
    if len(samples)!=5000 or len({x["original_id"] for x in samples})!=100:
        raise ValueError("Unexpected P1 source structure")
    buckets=defaultdict(list)
    for x in samples:
        ns=normalized(x["question"])
        if ns in excluded or numbered_signature(ns) in shape_main:
            continue
        answer=x["answer"].rsplit("####",1)[-1].strip()
        try:
            valid=Decimal(answer.replace(",","")).is_finite()
        except ArithmeticError:
            valid=False
        if "####" not in x["answer"] or not re.fullmatch(r"[+-]?[0-9.,]+",answer) or not valid:
            continue
        buckets[x["original_id"]].append(x)
    uses=sorted((k for k,b in buckets.items() if len(b)>=2),key=lambda k:preference("template",k))[:32]
    if len(uses)!=32:
        raise ValueError("Insufficient wholly distinct numerical variants")
    cohort=[]
    for group in sorted(uses):
        choices=sorted(buckets[group],key=lambda x:preference("instance",f"{group}/{x['instance']}"))[:2]
        for x in choices:
            row={"id":f"gsm-symbolic-p1-{group}-{x['instance']}","task":"gsm_diag",
                 "question":x["question"],"answer":x["answer"].rsplit("####",1)[-1].strip(),"group":group}
            question,budget=generation.prompt(row,config)
            ids=tokenizer.encode(question,add_special_tokens=False).ids
            cohort.append({"row":row,"ids":ids,"limit":budget,"shared":[],"split":0})
    if len({normalized(x["row"]["question"]) for x in cohort})!=64:
        raise ValueError("Selected P1 question texts overlap")
    donor_info=read(donor.donor.RECEIPT)
    donor_plan=read(donor.LOCK)
    if (donor_plan["prompt_sha256"]!=base["prompt_sha256"] or donor_plan["settings"]!=base["settings"] or
        donor_plan["controls"]!=base["controls"]):
        raise ValueError("Old full donor code cache uses a different original prompt or scorer protocol")
    donor_formal=donor.RUN/f"{donor.ROLE}.json"
    verify(donor_formal,read(donor.REPORT/"scores.json")["rows_sha256"])
    models={
        "reciprocal":{"path":checkpoint["path"],"weights":{"model.safetensors":checkpoint["weights_sha256"]}},
        "donor_only":{"path":donor_info["path"],"weights":{"model.safetensors":donor_info["weights_sha256"]}},
    }
    for name in ("code31","math31"):
        path=Path("data/models")/("olmo-code31" if name=="code31" else "olmo-math31")
        proof=read(path/"source.json")
        models[name]={"path":str(path),"weights":{e["path"]:e["lfs"]["oid"] for e in proof["entries"]
                                                    if e["path"].endswith(".safetensors")}}
    sources=(Path(__file__),formal.LOCK,formal.CHECKPOINT,screen.PLAN,prior.LOCK,canonical_code,
             donor.LOCK,donor.donor.RECEIPT,donor_formal,donor.REPORT/"scores.json",
             P1,prior.PLUS,prior.SYMBOLIC,Path(prior.__file__),Path(replay.__file__),Path(native.__file__),
             Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"),Path("src/drydistill/_isolated_python.py"),
             Path("data/diagnostics/gsm8k.jsonl"),Path("data/diagnostics/humaneval.jsonl"),
             Path("data/models/olmo-code31/source.json"),Path("data/models/olmo-math31/source.json"),
             *(Path(m["path"])/n for m in models.values() for n in ("tokenizer.json","config.json")),
             *(Path(f) for fs in base["controls"].values() for f in fs))
    plan={"sources":{str(p):sha(p) for p in sorted(set(sources))},"cohort":cohort,"roles":ROLES,
          "upstream":{"gsm_symbolic_p1":P1_SOURCE,"gsm_symbolic_main_exclusion":prior.SYMBOLIC_SOURCE,"humaneval_plus":prior.PLUS_SOURCE},
          "selection_seed":SEED,"number_templates":32,"variants_per_template":2,
          "bootstrap":base["bootstrap"],"settings":config,"parameters":base["parameters"],
          "prompt_ids_sha256":digest([(x["row"]["id"],x["ids"],x["limit"]) for x in cohort]),
          "math_models":models,"code_ids":code_ids,"code_exact_protocol":sha(formal.LOCK),
          "code_control_refs":base["controls"],"code_donor_raw":{"path":str(donor_formal),"sha256":sha(donor_formal)},
          "code_candidate_expected_path":str(formal.RAW/f"{formal.ROLE}.json"),
          "code_candidate_checkpoint":sha(formal.CHECKPOINT),
          "scope":"Hash-select two new P1 number variants per 32 fixed templates, excluding original exact questions, original blind cases and any exact or number-masked complete questions from preceding GSM-Symbolic main. The P1 source shares underlying GSM8K templates, which are the bootstrap clusters. "
                  "Freeze before reading current official scores or raw. For math, use same restored layer RoPE and natural greedy until actual EOS or identical token budget (without text trigger), no reuse of historical model curves. "
                  "HumanEval+ is a new assertion rejudge of exact original code prompts, not new prompt generation. Score only when original base assertions also pass. Keep separate from P1 math and exact formal evaluation. No fit, model selection, or weight updates."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    print("external freeze P1 & Plus",sha(LOCK),"P1",len(cohort),"Plus",len(code_ids),"limit",cohort[0]["limit"],flush=True)
    return plan


def expected(row_set, records):
    ids={x["row"]["id"] for x in row_set}
    if {r["id"] for r in records}!=ids or len(records)!=len(ids):
        raise ValueError("Missing or duplicate paired P1 records")


@torch.inference_mode()
def math(role,device):
    plan=freeze()
    output=RAW/f"{role}-p1.json"
    weights=plan["math_models"][role]
    checkpoint=digest(weights["weights"])
    if output.exists():
        result=read(output)
        verify(LOCK,result["protocol_sha256"])
        if result["weights_digest_sha256"]!=checkpoint:
            raise ValueError("Existing P1 arm used different weights")
        expected(plan["cohort"],result["rows"])
        return
    directory=Path(weights["path"])
    for f,d in weights["weights"].items():
        verify(directory/f,d)
    config=plan["settings"]
    tok=Tokenizer.from_file(config["tokenizer"])
    local=Tokenizer.from_file(str(directory/"tokenizer.json"))
    cases=plan["cohort"]
    for x in cases:
        prompt,limit=generation.prompt(x["row"],config)
        if x["limit"]!=limit or x["ids"]!=local.encode(prompt,add_special_tokens=False).ids:
            raise ValueError("Prompt tokenization or exact budget changed across arms")
    if digest([(x["row"]["id"],x["ids"],x["limit"]) for x in cases])!=plan["prompt_ids_sha256"]:
        raise ValueError("P1 ordered input fingerprint changed")
    torch.cuda.set_device(device)
    torch.manual_seed(config["seed"])
    model=load_checkpoint(directory,device)
    if sum(p.numel() for p in model.parameters())!=plan["parameters"] or {p.dtype for p in model.parameters()}!={torch.bfloat16}:
        raise ValueError("Not the declared native BF16 stock model")
    context=((max(len(x["ids"])+x["limit"] for x in cases)+63)//64)*64
    with olmo_layer_rope(model),decoder_layer_rope():
        decoder=Decoder(model,batch=16,context=context)
        checks_={c["row"]["id"]:native.initial_pair(model,decoder,c) for c in cases}
        stable=[c for c in cases if checks_[c["row"]["id"]]["passes"]]
        fallback=[c for c in cases if not checks_[c["row"]["id"]]["passes"]]
        print(role,"certified exact next action:",len(stable),"ordinary SDPA fallback:",len(fallback),flush=True)
        rows=replay.decode_batches(model,decoder,tok,stable,{},config["stops"],role,{})
        rows.extend(native.plain(model,x,tok,config["stops"]) for x in fallback)
    expected(cases,rows)
    group={x["row"]["id"]:x["row"]["group"] for x in cases}
    RAW.mkdir(parents=True,exist_ok=True)
    write_json(output,{"protocol_sha256":sha(LOCK),"weights_digest_sha256":checkpoint,"device":device,
                       "prompt_ids_sha256":plan["prompt_ids_sha256"],
                       "rows":[r|{"group":group[r["id"]]} for r in rows],
                       "native_cache_comparison":checks_,"native_fallback":[c["row"]["id"] for c in fallback]})
    print("saved external",role,len(rows),flush=True)


def paired_views(values, draws):
    return {"donor_only":paired(values[0]-values[1],draws[0]-draws[1]),
            "code31":paired(values[0]-values[2],draws[0]-draws[2]),
            "math31":paired(values[0]-values[3],draws[0]-draws[3]),
            "strongest_stock":paired(values[0]-values[2:].max(),draws[0]-draws[2:].max(0))}


def summarize_math():
    p=checks()
    by_role,raw_files={},{}
    for role in ROLES:
        f=RAW/f"{role}-p1.json"
        entry=read(f)
        verify(LOCK,entry["protocol_sha256"])
        if entry["weights_digest_sha256"]!=digest(p["math_models"][role]["weights"]) or entry["prompt_ids_sha256"]!=p["prompt_ids_sha256"]:
            raise ValueError("P1 raw result has wrong checkpoint or prompt digest")
        expected(p["cohort"],entry["rows"])
        by_role[role]={r["id"]:r for r in entry["rows"]}
        raw_files[role]=sha(f)
    order=[x["row"]["id"] for x in p["cohort"]]
    out={}
    for name in ("raw","raw_eos","explicit_eos"):
        values=np.array([[(r["raw"] if name=="raw" else r["raw"] and r["finish"]=="eos" if name=="raw_eos" else r["strict"])
                          for r in (by_role[role][key] for key in order)] for role in ROLES])
        clustered=values.reshape(len(ROLES),p["number_templates"],p["variants_per_template"]).mean(-1)
        point,dist=bootstrap({"math":clustered},*p["bootstrap"])
        out[name]={"counts":dict(zip(ROLES,map(int,values.sum(1)),strict=True)),
                   "paired":paired_views(point["math"],dist["math"])}
    finish={role:{m:sum(row["finish"]==m for row in indexed.values()) for m in ("eos","length")} for role,indexed in by_role.items()}
    write_json(REPORT/"math_scores.json",{"protocol_sha256":sha(LOCK),"raw_sha256":raw_files,"metrics":out,"math_finish":finish})
    print("P1 results",out,finish,flush=True)


def plus_source(plan):
    raw={}
    files={}
    for role,paths in plan["code_control_refs"].items():
        name="math31" if role=="math" else role
        f=next(Path(path) for path in paths if path.endswith("formal.jsonl"))
        verify(f,paths[str(f)])
        raw[name]=[json.loads(line) for line in f.read_text().splitlines()]
        files[name]=sha(f)
    donor_source=plan["code_donor_raw"]
    path=Path(donor_source["path"])
    verify(path,donor_source["sha256"])
    raw["donor_only"]=read(path)["rows"]
    files["donor_only"]=sha(path)
    candidate=Path(plan["code_candidate_expected_path"])
    de=read(candidate)
    verify(formal.LOCK,de["protocol_sha256"])
    verify(formal.CHECKPOINT,de["checkpoint_sha256"])
    if de["checkpoint_sha256"]!=plan["code_candidate_checkpoint"] or not all(de["verification"]["top1"]):
        raise ValueError("Wrong candidate or failed native official preflight")
    raw["reciprocal"]=de["rows"]
    files["reciprocal"]=sha(candidate)
    official=read(formal.LOCK)["expected_ids"]
    for rows in raw.values():
        if len(rows)!=1483 or {(r["task"],r["id"]) for r in rows}!={(t,i) for t,ii in official.items() for i in ii}:
            raise ValueError("HumanEval+ rejudge requires each complete exact original 1483-row arm")
    return {r:{x["id"]:x for x in raw[r] if x["task"]=="humaneval"} for r in ROLES},files


def summarize_code():
    p=checks()
    raw,files=plus_source(p)
    release,orig=prior.code_items()
    ids=p["code_ids"]
    def decide(role_id):
        role,i=role_id
        row=raw[role][i]
        if not row["correct"]:
            return "base_failed"
        item=orig[i] | {"tests":[prior.augmented_test(release[i])]}
        return generation.score(item,row["text"])["verdict"]
    pairs=[(r,i) for r in ROLES for i in ids]
    with ThreadPoolExecutor(max_workers=8) as pool:
        judged=dict(zip(pairs,pool.map(decide,pairs),strict=True))
    arm={r:{i:judged[r,i] for i in ids} for r in ROLES}
    val=np.array([[r[i]=="pass" for i in ids] for r in arm.values()])
    point,dist=bootstrap({"code":val},*p["bootstrap"])
    results={"counts":dict(zip(ROLES,map(int,val.sum(1)),strict=True)),"paired":paired_views(point["code"],dist["code"])}
    write_json(REPORT/"code_scores.json",{"protocol_sha256":sha(LOCK),"original_raw_sha256":files,
               "primary":results,"eligible":len(ids),"verdicts":arm})
    print("HumanEval+ exact-prompt augmented results",results,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","math","report-math","report-code"))
    parser.add_argument("--roles",choices=ROLES,nargs="+")
    parser.add_argument("--device",default="cuda:4")
    args=parser.parse_args()
    if args.stage=="math":
        for role in args.roles:
            math(role,args.device)
    else:
        {"freeze":freeze,"report-math":summarize_math,"report-code":summarize_code}[args.stage]()
