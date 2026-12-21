"""Same-cap P1 replication, fresh P1 templates, and independent HumanEval+ assertions."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_late_uniform_formal as official
from scripts import eval_olmo31_reciprocal_external as external
from scripts import olmo31_first_fork_state_patch as replay
from scripts import replay_olmo31_p1_cap as cap
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

REPORT = official.uniform.REPORT / "external"
RAW = official.uniform.RAW / "external"
LOCK = REPORT / "protocol.json"
NEW_ROLES = official.ROLES
REFERENCE = {"trace_donor": "donor_only", "trace_reciprocal": "reciprocal", "code31": "code31", "math31": "math31"}
ROLES = NEW_ROLES + tuple(REFERENCE)
SEED = 2026121925
read = official.read


def choose_p1(base):
    """Append two valid numeric variants from each of sixteen wholly new templates."""
    source = [json.loads(x) for x in external.P1.read_text().splitlines()]
    original_main = {external.numbered_signature(external.normalized(json.loads(x)["question"]))
                     for x in external.prior.SYMBOLIC.read_text().splitlines()}
    reserved = {external.numbered_signature(external.normalized(r["row"]["question"])) for r in base["cohort"]}
    official_cases = {external.normalized(r["question"]) for r in generation.load_rows("gsm8k")}
    all_old_templates = {r["row"]["group"] for r in base["cohort"]}
    tokenizer = Tokenizer.from_file(base["settings"]["tokenizer"])
    available = defaultdict(list)
    for x in source:
        group = x["original_id"]
        words = external.normalized(x["question"])
        shape = external.numbered_signature(words)
        if group in all_old_templates or shape in original_main or shape in reserved or words in official_cases:
            continue
        if "####" not in x["answer"]:
            continue
        g = x["answer"].rsplit("####", 1)[-1].strip()
        try:
            if not external.Decimal(g.replace(",", "")).is_finite():
                continue
        except ArithmeticError:
            continue
        row = {"id": f"gsm-symbolic-p1-{group}-{x['instance']}", "task": "gsm_diag", "question": x["question"],
               "answer": g, "group": group}
        prompt, limit = generation.prompt(row, base["settings"])
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        # Keep exactly the prior native short/long buffer sizes on the extension.
        if limit != 512 or len(ids) > 256:
            continue
        available[group].append({"row": row, "ids": ids, "shared": [], "split": 0})
    key = lambda scope, item: external.digest([SEED, scope, item])
    chosen = sorted((g for g, v in available.items() if len(v)>=2), key=lambda g: key("template", g))[:16]
    tail = [cell for g in sorted(chosen)
            for cell in sorted(available[g], key=lambda r: key("variant", r["row"]["id"]))[:2]]
    if len(tail) != 32 or len({external.normalized(x["row"]["question"]) for x in base["cohort"]+tail}) != 96:
        raise ValueError("P1 fresh balanced-cluster cohort failed coverage or exact uniqueness")
    return tail


def freeze():
    if LOCK.exists():
        op = read(LOCK)
        for name, d in op["sources"].items():
            verify(Path(name), d)
        return op
    base = external.checks()
    ext = cap.frozen()
    same = read(cap.ROOT/"scores_all.json")
    verify(cap.PLAN, same["protocol_sha256"])
    test = official.freeze()
    verify(external.P1, external.P1_SHA)
    added = choose_p1(base)
    models = {}
    files = [Path(__file__), Path(cap.__file__), Path(external.__file__), external.LOCK, external.P1,
             external.prior.SYMBOLIC, external.prior.PLUS, external.REPORT/"code_scores.json",
             cap.PLAN, cap.ROOT/"scores_all.json", official.LOCK, official.REPORT/"scores.json",
             Path(replay.__file__), Path("src/drydistill/generation.py"), Path("src/drydistill/code_test.py")]
    for role in NEW_ROLES:
        f = official.uniform.receipt(role)
        proof = read(f)
        verify(f, test["candidates"][role]["receipt_sha256"])
        code_output = official.RAW/f"{role}.json"
        verify(official.LOCK, read(code_output)["protocol_sha256"])
        verify(f, read(code_output)["checkpoint_sha256"])
        verify(code_output, read(official.REPORT/"scores.json")["raw_sha256"][role])
        files.extend((f,code_output))
        models[role] = {"path": proof["path"], "weights": {"model.safetensors": proof["weights_sha256"]}}
    archive = {}
    for role, old_role in REFERENCE.items():
        f = cap.RAW/f"{old_role}.json"
        verify(f, same["raw_sha256"][old_role])
        z = read(f)
        verify(cap.PLAN,z["protocol_sha256"])
        if z["old_prefix_exact"] != 64 or z["old_context"]!=768 or z["new_context"]!=1280:
            raise ValueError("Cannot reuse an unmatched historical 1024 reference")
        models[role] = base["math_models"][old_role]
        if z["weights_digest_sha256"] != external.digest(models[role]["weights"]):
            raise ValueError("Historical native cap baseline weights differ")
        files.append(f)
        archive[role] = {"path": str(f), "sha256": sha(f)}
    for m in models.values():
        files.extend(Path(m["path"])/f for f in ("config.json","tokenizer.json"))
    proof = {"sources":{str(f):sha(f) for f in sorted(set(files))}, "parameters":test["parameters"],
             "math_models":models, "math_reference_64":archive, "settings":base["settings"],
             "common":base["cohort"], "additional":added, "seed":SEED, "bootstrap":base["bootstrap"],
             "gains_and_dose":test["physical_intervention"],"plus_ids":base["code_ids"],
             "short_context":768,"long_context":1280,"short_budget":512,"long_budget":1024,"batch":16,
             "scope":"Unchanged rounded donor and its same reciprocal BF16 child. Reproduce the already used P1 64 under "
                     "the exact archived 512→1024 native KV geometry, then add two new variants for each of sixteen previously "
                     "unused P1 templates selected from fixed upstream content without outcome filtering. "
                     "For four frozen controls reuse the exactly matching older 64 paths and run the 32 additional items fresh. "
                     "Separate same-cohort reproduction, additional independent templates and pooled paired clusters. "
                     "Use real original HumanEval generations and identical expanded HumanEval+ reference assertions for code. No fitting or weight revision."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,proof)
    print("external rounded lock",sha(LOCK),"retained",len(base["cohort"]),"fresh",len(added),"plus",len(base["code_ids"]),flush=True)
    return proof


def block_generate(model, short, long, tok, items, stops, role):
    nums, lengths, done, out, finishes = [0]*16,[0]*16,[True]*16,[[] for _ in items],[None]*16
    for i,item in enumerate(items):
        y=replay.prefill(model,item)
        n=len(item["ids"])
        replay.put_cache(short,y.past_key_values,i,n)
        nums[i],lengths[i]=int(y.logits.argmax(-1)),n
    use_long=False
    joins=[]
    while any(done):
        for i,item in enumerate(items):
            if not done[i]:
                continue
            current=nums[i]
            eos=current in stops
            if not eos:
                out[i].append(current)
            if eos or len(out[i])==1024:
                finishes[i]="eos" if eos else "length"
                done[i]=False
                nums[i],lengths[i]=0,0
        if not any(done):
            break
        if not use_long and any(len(v)==512 for v in out):
            cap.move_cache(short,long,lengths,done,role)
            old_action,_=cap.roll(short,nums,lengths,done)
            new_action,advanced=cap.roll(long,nums,lengths,done)
            for i,on in enumerate(done):
                if on:
                    key=items[i]["row"]["id"]
                    if old_action[i]!=new_action[i]:
                        cap.audit_error(role,{"kind":"first_513","id":key,"short_token":old_action[i],"long_token":new_action[i]})
                    joins.append({"id":key,"first_new_action":new_action[i]})
            nums,lengths=new_action,advanced
            use_long=True
        else:
            nums,lengths=cap.roll(long if use_long else short,nums,lengths,done)
    records=[]
    for i,item in enumerate(items):
        row=item["row"]
        text=tok.decode(out[i],skip_special_tokens=False)
        raw=generation.score(row,text)
        records.append({"id":row["id"],"group":row["group"],"generated":out[i],"finish":finishes[i],
                        "raw":raw["correct"],"strict":int(finishes[i]=="eos" and replay.evaluation.m500.explicit_answer(
                            text,True)==external.native.Fraction(row["answer"].replace(",","")))})
    return records,joins


@torch.inference_mode()
def math(role,device):
    p=freeze()
    model_info=p["math_models"][role]
    path=RAW/f"{role}.json"
    if path.exists():
        verify(LOCK,read(path)["protocol_sha256"])
        return
    root=Path(model_info["path"])
    for name,h in model_info["weights"].items():
        verify(root/name,h)
    model=load_checkpoint(root,device)
    if sum(w.numel() for w in model.parameters())!=p["parameters"] or {w.dtype for w in model.parameters()}!={torch.bfloat16}:
        raise ValueError("Unexpected native stock BF16 weights")
    tok=Tokenizer.from_file(p["settings"]["tokenizer"])
    lt=Tokenizer.from_file(str(root/"tokenizer.json"))
    cases=p["common"]+p["additional"] if role in NEW_ROLES else p["additional"]
    if any(c["ids"]!=lt.encode(generation.prompt(c["row"],p["settings"])[0],add_special_tokens=False).ids for c in cases):
        raise ValueError("Native prompt tokens changed")
    events=[]
    output=[]
    start=monotonic()
    with patch.multiple(cap,ROOT=REPORT,PLAN=LOCK),olmo_layer_rope(model),decoder_layer_rope():
        short=Decoder(model,batch=16,context=768)
        long=Decoder(model,batch=16,context=1280)
        probes={x["row"]["id"]:external.native.initial_pair(model,short,x) for x in cases}
        if not all(q["passes"] for q in probes.values()):
            cap.audit_error(role,{"kind":"stock_to_flash_cache","failed":[k for k,q in probes.items() if not q["passes"]]})
        print(role,"native cached next token matched",len(probes),flush=True)
        for i in range(0,len(cases),16):
            chunk,joins=block_generate(model,short,long,tok,cases[i:i+16],p["settings"]["stops"],role)
            output.extend(chunk)
            events.extend(joins)
            print(role,"external P1",len(output),"/",len(cases),round(monotonic()-start,1),flush=True)
    p1_ids=[r["row"]["id"] for r in cases]
    if [r["id"] for r in output]!=p1_ids:
        raise ValueError("External exact input order changed")
    RAW.mkdir(parents=True,exist_ok=True)
    write_json(path,{"protocol_sha256":sha(LOCK),"weights_digest":external.digest(model_info["weights"]),
                     "rows":output,"native_probe":probes,"handoff":events,"wall_seconds":monotonic()-start})
    print(role,"sealed external",sha(path),flush=True)


def report_code():
    p=freeze()
    baseline=read(external.REPORT/"code_scores.json")
    verify(external.LOCK,baseline["protocol_sha256"])
    release,original=external.prior.code_items()
    ids=p["plus_ids"]
    arms={role:baseline["verdicts"][src] for role,src in REFERENCE.items()}
    checks={}
    for role in NEW_ROLES:
        raw=official.RAW/f"{role}.json"
        z=read(raw)
        verify(official.LOCK,z["protocol_sha256"])
        code={i["id"]:i for i in z["rows"] if i["task"]=="humaneval"}
        if len(code)!=164 or not all(i in code for i in ids):
            raise ValueError("Missing exact formal code item for augmented check")
        tests={i:original[i]|{"tests":[external.prior.augmented_test(release[i])]} for i in ids}
        def score_item(i):
            return generation.score(tests[i],code[i]["text"])["verdict"] if code[i]["correct"] else "base_failed"
        with ThreadPoolExecutor(max_workers=8) as pool:
            arms[role]=dict(zip(ids,pool.map(score_item,ids),strict=True))
        checks[role]=sha(raw)
    values=np.array([[arms[role][i]=="pass" for i in ids] for role in ROLES])
    point,draw=bootstrap({"code":values},*p["bootstrap"])
    write_json(REPORT/"code_scores.json",{"protocol_sha256":sha(LOCK),"raw_candidate_sha256":checks,
               "old_execution_report_sha256":sha(external.REPORT/"code_scores.json"),
               "counts":dict(zip(ROLES,map(int,values.sum(1)),strict=True)), "rows":arms,
               "paired":summaries(point["code"],draw["code"])})
    print("external HumanEval+ counts",dict(zip(ROLES,map(int,values.sum(1)),strict=True)),flush=True)


def summaries(v,d):
    return {
        "gain_in_uniform":paired(v[1]-v[0],d[1]-d[0]),
        "gain_in_trace":paired(v[3]-v[2],d[3]-d[2]),
        "transfer_interaction":paired((v[1]-v[0])-(v[3]-v[2]),(d[1]-d[0])-(d[3]-d[2])),
        "uniform_reciprocal_vs_trace_reciprocal":paired(v[1]-v[3],d[1]-d[3]),
        "uniform_reciprocal_vs_strongest_teacher":paired(v[1]-v[4:].max(),d[1]-d[4:].max(0)),
    }


def report_math(retained_only):
    p=freeze()
    results={}
    files={}
    for role in ROLES:
        f=RAW/f"{role}.json"
        if role in NEW_ROLES or not retained_only:
            actual=read(f)
            verify(LOCK,actual["protocol_sha256"])
            if actual["weights_digest"]!=external.digest(p["math_models"][role]["weights"]):
                raise ValueError("Generated an unregistered model")
            new=actual["rows"]
            files[role]=sha(f)
        else:
            new=[]
        if role in REFERENCE:
            src=p["math_reference_64"][role]
            verify(Path(src["path"]),src["sha256"])
            new=read(Path(src["path"]))["rows"]+new
        results[role]={r["id"]:r for r in new}
    views=(("retained_64",p["common"]),)
    if not retained_only:
        views+=(("new_32",p["additional"]),("pooled_96",p["common"]+p["additional"]))
    out={}
    for tag,cases in views:
        keys=[c["row"]["id"] for c in cases]
        out[tag]={}
        for mode in ("raw","true_eos","explicit_eos"):
            def flag(r):
                if mode=="raw": return r["raw"]
                if mode=="true_eos": return r["raw"] and r["finish"]=="eos"
                return r["strict"]
            y=np.array([[flag(results[role][k]) for k in keys] for role in ROLES])
            point,draw=bootstrap({"math":y.reshape(len(ROLES),len(keys)//2,2).mean(-1)},*p["bootstrap"])
            out[tag][mode]={"count":dict(zip(ROLES,map(int,y.sum(1)),strict=True)),
                            "paired":summaries(point["math"],draw["math"])}
    destination=REPORT/("math_retained_64.json" if retained_only else "math_scores.json")
    write_json(destination,{"protocol_sha256":sha(LOCK),"raw_sha256":files,"metrics":out})
    print("external P1 results",out,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","run","report-math","report-code"))
    parser.add_argument("--roles",nargs="+",choices=ROLES)
    parser.add_argument("--device",default="cuda:4")
    parser.add_argument("--retained-only",action="store_true")
    args=parser.parse_args()
    if args.stage=="run":
        torch.cuda.set_device(args.device)
        for name in args.roles:
            math(name,args.device)
    elif args.stage=="report-math":
        report_math(args.retained_only)
    elif args.stage=="report-code":
        report_code()
    else:
        freeze()
