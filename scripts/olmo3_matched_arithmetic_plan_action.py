"""Test one teacher-informed operation choice on the recipient before merging its weight fit."""

import argparse
import re
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from scripts import olmo3_phase_arithmetic_memo as memo
from scripts import olmo3_verified_math_low_rank_branch as rank
from scripts.ifeval_run import sha, verify, write_json

TRIAL, BENCH, PROOF = memo.PREVIOUS, memo.BENCH, memo.proof
REPORT = TRIAL.REPORT / "matched_arithmetic_plan_action"
WORK = TRIAL.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
SUMMARY = REPORT / "paired.json"
WEIGHTS = WORK / "merged_down_projection.safetensors"
N_SUPPORT, N_TEST, CAP, RANK = 12, 8, 384, 4
FOIL = {"+":"-", "-":"+", "*":"/", "/":"*"}
LABELS = ("A","B")
NUM = re.compile(r"(?<![\w/])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w/])\d+(?:\.\d+)?(?:/\d+)?")


def order(tag,key):
    return sha256(f"drydistill/verified-plan-choice-v1/{tag}/{key}".encode()).digest()


def candidate_operation(text,equations,final):
    original = set()
    for raw in NUM.findall(text):
        try:
            original.add(Fraction(raw.replace(",","")))
        except (ValueError,ZeroDivisionError):
            continue
    lexicon = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
               "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
               "nineteen", "twenty")
    words = set(re.findall(r"[a-z]+", text.casefold()))
    original.update(Fraction(i) for i,n in enumerate(lexicon) if n in words)
    if words & {"twice", "double", "doubles", "doubled"}:
        original.add(Fraction(2))
    if "half" in words:
        original.add(Fraction(1,2))
    if "quarter" in words:
        original.add(Fraction(1,4))
    for step in equations:
        a,b,c,op = (step[k] for k in ("a","b","c","op"))
        if (a not in original or b not in original or not all(0<x<=1_000_000 for x in (a,b)) or c<=0
            or str(c)==final or (op in "+-" and a==b)):
            continue
        wrong = PROOF.OPS[FOIL[op]](a,b)
        if wrong<=0 or wrong==c or str(wrong)==final:
            continue
        return {"a":str(a),"b":str(b),"operator":op,"foil_operator":FOIL[op],"verified_intermediate":str(c),"foil_internal_result":str(wrong)}
    return None


def prompt_for(tok,q,op,label):
    math = f"{op['a']} {op['operator']} {op['b']}"
    foil = f"{op['a']} {op['foil_operator']} {op['b']}"
    choices = (math,foil) if label=="A" else (foil,math)
    header = ("Choose a useful starting calculation for the word problem. On the first line give A or B. "
              "Then solve the entire problem in a short calculation. Give the exact final value as Answer: <number> and stop.\n\n")
    prompt = header+q["question"].strip()+f"\n\nA. {choices[0]}\nB. {choices[1]}\n\nPlan:\n"
    p = tok.encode(prompt,add_special_tokens=False).ids
    ids = {x:tok.encode(x,add_special_tokens=False).ids for x in LABELS}
    if any(len(v)!=1 or tok.encode(prompt+k,add_special_tokens=False).ids!=p+v for k,v in ids.items()):
        raise ValueError("The two plan actions must be distinct one-token continuations")
    return q|{"prompt":prompt,"input_ids":p,"source_operation":op,"source_label":label,
              "source_token":ids[label][0],"foil_token":ids["B" if label=="A" else "A"][0],"label_ids":{k:v[0] for k,v in ids.items()}}


def freeze():
    if LOCK.exists():
        return reopen()
    receiver=BENCH.read(BENCH.JOINT)
    tok_path=Path(receiver["path"])/"tokenizer.json"
    verify(tok_path,receiver["files"]["tokenizer.json"])
    tok=Tokenizer.from_file(str(tok_path))
    old=BENCH.read(TRIAL.LOCK)
    phase=BENCH.read(memo.LOCK)
    past_fit=BENCH.read(rank.LOCK)
    previous_plan=TRIAL.REPORT/"verified_math_plan_branch"/"protocol.json"
    plan_before=BENCH.read(previous_plan)
    prior_questions=old["support"]+[x["case"] for x in phase["supports"]]+past_fit["math_eval"]
    exclude={BENCH.gsm.rate.diag.words(q["question"]) for q in prior_questions}
    source=BENCH.read(memo.SOURCE)
    verify(memo.ARCHIVE,source["protocol_sha256"])
    archive=BENCH.read(memo.ARCHIVE)
    rows={r["id"]:r for r in source["rows"] if r["strict"] and r["finish"]=="eos"}
    pool=[]
    for q in archive["cases"]:
        key=q["id"]
        normalized=BENCH.gsm.rate.diag.words(q["question"])
        if key not in rows or normalized in exclude or str(rows[key]["answer"])!=q["gold"]:
            continue
        operation=candidate_operation(q["question"],memo.argument.indexed_equations(rows[key]["text"]),q["gold"])
        if operation is not None:
            pool.append(({k:q[k] for k in ("id","author_row_index","question","gold")},operation))
    pool.sort(key=lambda x:order("calibration",x[0]["id"]))
    if len(pool)<N_SUPPORT:
        raise ValueError(f"Only {len(pool)} unused teacher-verified calculation-plan supports")
    support=[prompt_for(tok,q,operation,LABELS[i%2]) for i,(q,operation) in enumerate(pool[:N_SUPPORT])]
    hist,keys,shapes,grams=BENCH.history()
    for q in archive["cases"]+prior_questions:
        key=BENCH.gsm.rate.diag.words(q["question"])
        keys.add(key);shapes.add(BENCH.gsm.template(key));grams.update(BENCH.gsm.rate.diag.grams(key))
    eval_pool=[]; eval_ops={}
    for idx,q in enumerate(BENCH.gsm.author_train()):
        steps=BENCH.gsm.verified_steps(q["answer"])
        if len(steps)<4:
            continue
        try:
            answer=str(Fraction(q["answer"].rpartition("####")[2].strip().replace(",","")))
        except (ValueError,ZeroDivisionError):
            continue
        equations=memo.argument.indexed_equations("\n".join(f"{a}={b}" for a,b in steps.items()))
        option=candidate_operation(q["question"],equations,answer)
        if option is None:
            continue
        id_=f"plan-causal-fresh-{idx}"
        eval_ops[id_]=option
        eval_pool.append({"id":id_,"author_row_index":idx,"question":q["question"],"gold":answer,"verified_steps":len(steps),"kind":"hard"})
    eval_rows,_=BENCH.select(eval_pool,{"hard":N_TEST},"kind",keys,shapes,grams,"recipient-plan-hard-eval-v1")
    evaluate=[prompt_for(tok,q,eval_ops[q["id"]],LABELS[i%2]) for i,q in enumerate(eval_rows)]
    deps=(Path(__file__),Path(memo.argument.__file__),Path(PROOF.__file__),Path(rank.__file__),Path(TRIAL.__file__),
          Path("src/drydistill/olmo_rope.py"),BENCH.JOINT,tok_path,memo.ARCHIVE,memo.SOURCE,TRIAL.LOCK,memo.LOCK,
          rank.earlier.LOCK,rank.LOCK,previous_plan,BENCH.TRAIN,*(Path(x) for x in hist if REPORT not in Path(x).parents))
    protocol={"pins":{str(p):sha(p) for p in sorted(set(deps),key=str)},"receiver":receiver,"archive_support":support,
              "independent_hard":evaluate,"code_fit":plan_before["code_fit"],"code_eval":plan_before["code_eval"],
              "cap":CAP,"stops":BENCH.STOPS,"rank":RANK,"layer":rank.LAYER,"minimum_matched_strict_releases":2,
              "minimum_distinct_released_labels":2,"max_competitive_gap":8.0,"matrix_relative_limit":.004,
              "fixed_56_opened":False,"fixed_48_32_opened":False,
              "left_side_scope":"Arithmetic alternatives are ranked from an independently correct teacher's archived existing native proof. "
                  "They use quantities given directly in the question and omit both computed outcomes. At the identical recipient Plan cache, "
                  "compare the actual unforced continuation, the one source-plan label, and an equal-length foil label. No equation, digits, "
                  "answer or stop token is forced. Use only actual unique strict releases with identical native cache replay and both labels "
                  "before any weight fitting. The separate hard evaluation uses previously unused author train questions with at least four "
                  "verified operations. No independent model outputs affect selection or fitting."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,protocol)
    print("frozen plan",len(support),len(evaluate),Counter(q["source_operation"]["operator"] for q in support),sha(LOCK),flush=True)
    return protocol


def reopen():
    p=BENCH.read(LOCK)
    for name,digest in p["pins"].items():
        verify(Path(name),digest)
    return p


def prompt_archive_path(gpu):
    return WORK/f"causal_gpu{gpu}.json"


@torch.inference_mode()
def test_archive(protocol,gpu):
    path=prompt_archive_path(gpu)
    if path.exists():
        verify(LOCK,BENCH.read(path)["protocol_sha256"])
        return
    net,tok=TRIAL.open_role({"models":{"student":protocol["receiver"]}},"student",torch.device(f"cuda:{gpu}"))
    observations=[]
    with PROOF.action.steppable(net) as step:
        for q in protocol["archive_support"][gpu-3::2]:
            state=step(q["input_ids"])
            score=state.logits[0,-1].float()
            native_id=int(score.argmax())
            match=(native_id==q["source_token"])
            target_gap=float(score[native_id]-score[q["source_token"]])
            foil_gap=float(score[native_id]-score[q["foil_token"]])
            native=PROOF.branch_rollout(step,tok,q,protocol,state,[],[native_id])[0]
            row={"id":q["id"],"label":q["source_label"],"native_first":native_id,"native_already_source":match,"native":native,
                 "teacher_action_gap":target_gap,"foil_action_gap":foil_gap,"screened":False,"accepted":False}
            if not native["strict"] and not match:
                true=PROOF.branch_rollout(step,tok,q,protocol,state,[],[q["source_token"]])[0]
                false=native if native_id==q["foil_token"] else PROOF.branch_rollout(step,tok,q,protocol,state,[],[q["foil_token"]])[0]
                replay=PROOF.branch_rollout(step,tok,q,protocol,state,[],[native_id])[0]
                identical=replay==native
                single=identical and true["strict"] and not false["strict"]
                row.update(screened=True,teacher=true,foil=false,native_replay_exact=identical,
                           teacher_specific_strict=single,accepted=single and target_gap<=protocol["max_competitive_gap"])
            observations.append(row)
            print(gpu,q["id"],q["source_label"],"native",native["strict"],"native_says_source",match,
                  "stricter",row.get("teacher_specific_strict"),"target_gap",round(target_gap,3),flush=True)
    write_json(path,{"protocol_sha256":sha(LOCK),"gpu":gpu,"rows":observations})


def archive_records(plan):
    rows={}; pins={}
    for gpu in (3,4):
        path=prompt_archive_path(gpu)
        raw=BENCH.read(path)
        verify(LOCK,raw["protocol_sha256"])
        expected=[q["id"] for q in plan["archive_support"][gpu-3::2]]
        if raw["gpu"]!=gpu or [r["id"] for r in raw["rows"]]!=expected:
            raise ValueError("The causal archive case order changed")
        rows.update((r["id"],r) for r in raw["rows"])
        pins[str(path)]=sha(path)
    return rows,pins


def local_target(net,q,plan):
    scratch=q|{"reference_tokens":[q["source_token"]],"marks":[{"offset":0,"token":q["source_token"],"kind":"first_plan"}]}
    scores,capture=rank.branch_features(net,plan,scratch)
    want=q["source_token"]
    rival=int(scores[0].argmax())
    gap=float(scores[0,rival]-scores[0,want])
    if rival==want or gap>plan["max_competitive_gap"]:
        raise ValueError("The trained action must retain its original recipient competition")
    readout=(net.lm_head.weight[want].float()-net.lm_head.weight[rival].float()).cpu()
    eps=net.config.rms_norm_eps
    final=net.model.norm.weight.detach().float().cpu()
    post=net.model.layers[plan["layer"]].post_feedforward_layernorm.weight.detach().float().cpu()
    d1=rank.norm_backprop(readout,final,capture["hidden"][0],eps)
    direction=rank.norm_backprop(d1,post,capture["raw"][0],eps)
    delta=direction*((gap+.375)/direction.square().sum().clamp_min(1e-12))
    return capture["z"][0],delta


@torch.inference_mode()
def fit(plan,gpu):
    records,pins=archive_records(plan)
    accepted=[q for q in plan["archive_support"] if records[q["id"]]["accepted"]]
    screened=[q for q in records.values() if q["screened"]]
    stats={"archive_n":len(records),"archive_native_strict":sum(x["native"]["strict"] for x in records.values()),
           "archive_native_correct_plan":sum(x["native_already_source"] for x in records.values()),"actual_matched_forks":len(screened),
           "teacher_strict_in_screened":sum(x["teacher"]["strict"] for x in screened),"foil_strict_in_screened":sum(x["foil"]["strict"] for x in screened),
           "exact_native_replays":sum(x["native_replay_exact"] for x in screened),
           "teacher_specific_strict":sum(x["teacher_specific_strict"] for x in screened),
           "accepted_eligible_ids":[q["id"] for q in accepted],"accepted_label_histogram":dict(Counter(q["source_label"] for q in accepted))}
    report={"protocol_sha256":sha(LOCK),"raw_sha256":pins,**stats,"independent_opened":False,"fixed_56_opened":False,
            "outcome":"insufficient label-balanced causal strict archive releases"}
    if len(accepted)<plan["minimum_matched_strict_releases"] or len({q["source_label"] for q in accepted})<plan["minimum_distinct_released_labels"]:
        write_json(FIT,report)
        print(stats,flush=True)
        return
    net,tok=TRIAL.open_role({"models":{"student":plan["receiver"]}},"student",torch.device(f"cuda:{gpu}"))
    down=net.model.layers[plan["layer"]].mlp.down_proj.weight
    original=down.detach().cpu().clone()
    supervised=[local_target(net,q,plan) for q in accepted]
    guards=[]
    for q in plan["code_fit"]:
        _,capture=rank.branch_features(net,plan,q)
        guards.extend(capture["z"])
    inputs=torch.stack([x for x,_ in supervised]+[2*x for x in guards])
    ideal=torch.stack([d for _,d in supervised])
    zero=torch.zeros(len(guards),ideal.shape[1],dtype=ideal.dtype)
    positive=rank.ridge(inputs,torch.cat([ideal,zero]),min(len(accepted),plan["rank"]))
    sign=torch.ones(ideal.shape[1]); where=torch.randperm(len(sign),generator=torch.Generator().manual_seed(29411));sign[where[:len(sign)//2]]=-1
    null=rank.ridge(inputs,torch.cat([ideal*sign,zero]),min(len(accepted),plan["rank"]))
    merged,dose=rank.equalize(original,positive,null,plan["matrix_relative_limit"])
    with PROOF.action.steppable(net) as step:
        results={}
        for role,weight in zip(("teacher","scrambled"),merged,strict=True):
            down.copy_(weight.to(net.device))
            rows=[]
            for q in accepted:
                state=step(q["input_ids"])
                first=int(state.logits[0,-1].argmax())
                score=PROOF.branch_rollout(step,tok,q,plan,state,[],[first])[0]
                rows.append({"id":q["id"],"strict":score["strict"],"first":first,"matched_source":first==q["source_token"]})
            results[role]=rows
    down.copy_(original.to(net.device))
    report.update(quantized_relative_matrix_dose=dose,unforced_archive_after_merge=results)
    successes=[row for row in results["teacher"] if row["strict"] and row["matched_source"]]
    settled={q["id"]:q["source_label"] for q in accepted}
    if (len(successes)<2 or len({settled[x["id"]] for x in successes})<2 or
            sum(x["strict"] for x in results["teacher"])<=sum(x["strict"] for x in results["scrambled"])):
        report["outcome"]="causal fork witnesses were not inherited across both labels by merged weights"
        write_json(FIT,report)
        return
    save_file({"native":original,"teacher":merged[0],"scrambled":merged[1]},WEIGHTS,metadata={"protocol_sha256":sha(LOCK)})
    report.update(outcome="physical recipient candidate",weight_sha256=sha(WEIGHTS))
    write_json(FIT,report)


@torch.inference_mode()
def independent(plan,gpu):
    registration=BENCH.read(FIT)
    verify(LOCK,registration["protocol_sha256"])
    verify(WEIGHTS,registration["weight_sha256"])
    if registration["outcome"]!="physical recipient candidate":
        raise ValueError("No causal archive fit is qualified to open the independent questions")
    net,tok=TRIAL.open_role({"models":{"student":plan["receiver"]}},"student",torch.device(f"cuda:{gpu}"))
    down=net.model.layers[plan["layer"]].mlp.down_proj.weight
    weights=load_file(WEIGHTS)
    groups={}
    with PROOF.action.steppable(net) as step:
        for role,mat in weights.items():
            down.copy_(mat.to(net.device))
            if not torch.equal(down.detach().cpu(),mat):
                raise ValueError("BF16 matrix physical readback failed")
            rows=[]
            for q in plan["independent_hard"][gpu-3::2]:
                state=step(q["input_ids"])
                first=int(state.logits[0,-1].argmax())
                r=PROOF.branch_rollout(step,tok,q,plan,state,[],[first])[0]
                rows.append({"id":q["id"],"native_first":first,"source_correct":first==q["source_token"],**r})
            groups[role]=rows
    write_json(WORK/f"independent_gpu{gpu}.json",{"fit_sha256":sha(FIT),"gpu":gpu,"rows":groups})


def summarize(plan):
    fit=BENCH.read(FIT)
    verify(LOCK,fit["protocol_sha256"])
    original=bench_archive_summary(plan)
    result={"fit_sha256":sha(FIT),"outcome":fit["outcome"],"fixed_56_opened":False,"fixed_48_32_opened":False,
            "causal_support":original,"independent_opened":False}
    if fit["outcome"]=="physical recipient candidate":
        paths=[WORK/f"independent_gpu{g}.json" for g in (3,4)]
        if all(path.exists() for path in paths):
            totals={k:[] for k in ("native","teacher","scrambled")}
            for gpu,path in zip((3,4),paths,strict=True):
                raw=BENCH.read(path)
                verify(FIT,raw["fit_sha256"])
                for role,rows in raw["rows"].items():
                    if [r["id"] for r in rows]!=[q["id"] for q in plan["independent_hard"][gpu-3::2]]:
                        raise ValueError("Independent hard evaluation order changed")
                    totals[role].extend({k:r[k] for k in ("id","correct","strict","terminal","native_first","source_correct")} for r in rows)
            result.update(independent_opened=True,independent=totals)
    write_json(SUMMARY,result)
    print({k:v for k,v in fit.items() if k!="unforced_archive_after_merge"},flush=True)


def bench_archive_summary(plan):
    rows,_=archive_records(plan)
    return {key:{k:v[k] for k in ("label","native_first","native_already_source","teacher_action_gap","foil_action_gap","screened","accepted")}
            |{role:{field:v[role][field] for field in ("strict","correct","answer","terminal")} for role in ("native","teacher","foil") if role in v}
            for key,v in rows.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","fit","independent","report"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args=parser.parse_args()
    plan=freeze()
    if args.mode=="freeze":
        return
    if args.mode=="report":
        summarize(plan)
        return
    if args.gpu is None:
        parser.error("This stage requires a GPU")
    with TRIAL.device_lease(args.gpu):
        if args.mode=="probe":
            test_archive(plan,args.gpu)
        elif args.mode=="fit":
            fit(plan,args.gpu)
        else:
            independent(plan,args.gpu)


if __name__=="__main__":
    main()
