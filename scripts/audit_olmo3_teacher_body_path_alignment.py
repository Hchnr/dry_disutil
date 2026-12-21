"""Compare on-policy teacher-body arithmetic transfer to matched history controls."""

import argparse
from collections import Counter, deque
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_graft_archive_plan_complement as archive
from scripts.ifeval_run import sha, verify, write_json


PILOT = archive.PILOT
REPORT = PILOT.REPORT / "math_teacher_path_alignment"
WORK = PILOT.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
REFERENCE = Path("reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/protocol.json")
ARMS = ("native", "aligned", "lag", "cross_case")
CAP, LAG, START, STOP, STRENGTH, QUOTA = 1152, 16, 16, 144, 0.35, 8


def freeze():
    if LOCK.exists():
        protocol=PILOT.READ(LOCK)
        for path,digest in protocol["pins"].items():
            verify(Path(path),digest)
        return protocol
    original=archive.OLD/"plan.json"
    scores_path=archive.OLD/"scores.json"
    plan,scores=PILOT.READ(original),PILOT.READ(scores_path)
    verify(original,scores["plan_sha256"])
    verify(archive.RAW,scores["trajectory_sources"]["math31"]["sha256"])
    excluded={q["id"] for q in archive.freeze()["cases"]}
    spec=PILOT.READ(PILOT.graft.MODEL)
    source=PILOT.READ(REFERENCE)["models"]["math31"]
    student_tok=Path(spec["path"])/"tokenizer.json"
    teacher_tok=Path(source["path"])/"tokenizer.json"
    verify(student_tok,spec["files"]["tokenizer.json"])
    verify(teacher_tok,source["tokenizer_sha256"])
    student,teacher=(Tokenizer.from_file(str(p)) for p in (student_tok,teacher_tok))
    systems=scores["per_question"]["1536"]
    raws={r["id"]:r for r in PILOT.READ(archive.RAW)["rows"]}
    allowed=[]
    for row in plan["cohort"]:
        source_row=row["row"]
        index=source_row["id"]
        witness=systems["math31"][index]
        if index in excluded or not witness["eos_explicit_correct"] or witness["tokens"]>CAP:
            continue
        if raws[index]["finish"]!="eos":
            raise ValueError("Previous native source witness lost EOS")
        ids=row["input"]
        if any(student.id_to_token(i)!=teacher.id_to_token(i) for i in ids):
            raise ValueError(f"Incompatible prompt vocabulary IDs for {index}")
        allowed.append({"id":index,"input_ids":ids,"gold":str(Fraction(source_row["answer"].replace(",",""))),
                        "subject":source_row["subject"],"source_tokens":witness["tokens"],
                        "code_reference_strict":systems["code31"][index]["eos_explicit_correct"]})
    allowed.sort(key=lambda x:(x["code_reference_strict"],
                              sha256(f"teacher-body-path-v1/{x['id']}".encode()).digest()))
    cases=allowed[:QUOTA]
    if len(cases)!=QUOTA:
        raise ValueError(f"Expected {QUOTA} fixed prior natural teacher witnesses, got {len(cases)}")
    all_aliases={i for i in range(student.get_vocab_size()) if student.id_to_token(i)!=teacher.id_to_token(i)}
    all_aliases.update(plan["stops"])
    receipt={"pins":{str(p):sha(p) for p in (Path(__file__),original,scores_path,archive.RAW,archive.LOCK,
                                             REFERENCE,PILOT.graft.MODEL,student_tok,teacher_tok,Path(PILOT.TRIAL.__file__))},
             "scope":"Eight previously exposed MATH500 tasks with native correct Math3.1 completion by 1152 "
                     "tokens and no old early-plan intervention. Fixed shared prefill and generation. On-policy "
                     "teacher has exactly the generated history of each receiver branch. Apply only bounded "
                     "same-state teacher body direction through fixed student output head, versus equal-dose "
                     "lagged history and matched-step wrong-question teacher body. No text or gold is supplied "
                     "during generation. Both control logit vectors are scale-matched after removing special IDs. "
                     "After the fixed early window all branches are natively greedy until exact EOS or length.",
             "cases":cases,"cap":CAP,"batch":8,"cases_per_batch":2,"gpus":[1,2],
             "teacher":source,"student":spec,"stops":plan["stops"],"reserved_or_stop":sorted(all_aliases),
             "start":START,"stop":STOP,"lag":LAG,"strength":STRENGTH,"arms":list(ARMS),"independent_opened":False}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,receipt)
    print("frozen matched path",sha(LOCK),[(x["id"],x["source_tokens"]) for x in cases],flush=True)
    return receipt


def logits_from_hidden(student,hidden):
    return torch.nn.functional.linear(hidden,student.lm_head.weight,student.lm_head.bias).float()


def student_step(student,ids,mask,previous,prompt):
    positions=mask.long().cumsum(-1)-1
    positions.masked_fill_(mask==0,1)
    positions=positions[:, -ids.shape[1]:]
    result=student(input_ids=ids,attention_mask=mask,position_ids=positions,
                   past_key_values=previous,use_cache=True,logits_to_keep=1)
    return result.logits[:, -1].float(),result.past_key_values


def teacher_step(teacher,ids,mask,previous):
    positions=mask.long().cumsum(-1)-1
    positions.masked_fill_(mask==0,1)
    positions=positions[:, -ids.shape[1]:]
    result=teacher.model(input_ids=ids,attention_mask=mask,position_ids=positions,
                         past_key_values=previous,use_cache=True)
    return result.last_hidden_state[:,-1],result.past_key_values


def centered_delta(proposal,before,mask):
    shift=(proposal-before).masked_fill(mask,0)
    count=shift.shape[-1]-int(mask.sum())
    mean=shift.sum(-1,keepdim=True)/count
    return (shift-mean).masked_fill(mask,0)


def normalized(shift,magnitude):
    norm=torch.linalg.vector_norm(shift,dim=-1,keepdim=True)
    return shift * (magnitude/norm.clamp_min(1e-12))


@torch.inference_mode()
def batch_decode(student,teacher,tok,plan,questions):
    device=student.device
    pad=student.config.pad_token_id
    order=[]
    for j,q in enumerate(questions):
        offset=int(sha256(q["id"].encode()).hexdigest(),16)%len(ARMS)
        roles=ARMS[offset:]+ARMS[:offset]
        order.extend((j,role) for role in roles)
    cross=torch.tensor([order.index((1-j,role)) for j,role in order],device=device)
    width=max(len(q["input_ids"]) for q in questions)
    ids=torch.tensor([[pad]*(width-len(questions[j]["input_ids"]))+questions[j]["input_ids"] for j,_ in order],
                     device=device)
    mask=torch.tensor([[0]*(width-len(questions[j]["input_ids"]))+[1]*len(questions[j]["input_ids"]) for j,_ in order],
                      device=device)
    seed=GenerationConfig(do_sample=False,pad_token_id=pad,eos_token_id=plan["stops"],use_cache=True,
                          max_new_tokens=plan["start"])
    official=student.generate(input_ids=ids,attention_mask=mask,generation_config=seed).tolist()
    banned=torch.zeros(student.lm_head.weight.shape[0],device=device,dtype=torch.bool)
    banned[plan["reserved_or_stop"]+[pad]]=True
    lag=deque(maxlen=plan["lag"]+1)
    roles_to_idx={role:torch.tensor([i for i,(_,tag) in enumerate(order) if tag==role],device=device)
                  for role in ARMS[1:]}
    results=[[] for _ in order]
    ended=[False for _ in order]
    stats=[{"active":0,"changed":0,"logit_l2_total":0.,"max_norm_mismatch":0.,"absent_cross":0} for _ in order]
    student_cache=teacher_cache=None
    prefill=True
    for step in range(plan["cap"]):
        baseline,student_cache=student_step(student,ids,mask,student_cache,prefill)
        if prefill and not all(torch.equal(baseline[i],baseline[order.index((j,ARMS[0]))])
                               for i,(j,_) in enumerate(order)):
            raise ValueError("Identical-prompt prefill logits diverged within a case")
        prefill=False
        if step<plan["stop"]:
            hidden,teacher_cache=teacher_step(teacher,ids,mask,teacher_cache)
            lag.append(logits_from_hidden(student,hidden))
        else:
            teacher_cache=None
            lag.clear()
        chosen=baseline.argmax(-1)
        if plan["start"]<=step<plan["stop"]:
            current=lag[-1]
            current_dir=centered_delta(current,baseline,banned)
            current_l2=torch.linalg.vector_norm(current_dir,dim=-1,keepdim=True)
            wrong_time=centered_delta(lag[0],baseline,banned)
            wrong_case=centered_delta(current.index_select(0,cross),baseline,banned)
            # A finished neighboring item cannot supply a live wrong-case state.
            inactive_cross=torch.tensor([ended[i] for i in cross.tolist()],device=device,dtype=torch.bool)
            wrong_case=torch.where(inactive_cross[:,None],wrong_time,wrong_case)
            shifts={"aligned":current_dir,"lag":normalized(wrong_time,current_l2),
                    "cross_case":normalized(wrong_case,current_l2)}
            for arm,indices in roles_to_idx.items():
                delta=shifts[arm].index_select(0,indices)*plan["strength"]
                old=chosen.index_select(0,indices)
                mixed=(baseline.index_select(0,indices)+delta).masked_fill(banned,-torch.inf).argmax(-1)
                allow=~banned.index_select(0,old)
                chosen[indices]=torch.where(allow,mixed,old)
                norms=torch.linalg.vector_norm(delta,dim=-1).tolist()
                goals=(current_l2[indices,0]*plan["strength"]).tolist()
                for i,was,now,changed_norm,expected,active in zip(indices.tolist(),old.tolist(),mixed.tolist(),
                                                                  norms,goals,allow.tolist(),strict=True):
                    if ended[i] or not active:
                        continue
                    stats[i]["active"]+=1
                    stats[i]["changed"]+=was!=now
                    stats[i]["logit_l2_total"]+=changed_norm
                    stats[i]["max_norm_mismatch"]=max(stats[i]["max_norm_mismatch"],abs(changed_norm-expected))
                    stats[i]["absent_cross"]+=arm=="cross_case" and ended[order.index((1-order[i][0],arm))]
        next_ids=chosen.tolist()
        for i,token in enumerate(next_ids):
            if ended[i]:
                continue
            results[i].append(token)
            if token in plan["stops"]:
                ended[i]=True
        if step==plan["start"]-1:
            for i,answer in enumerate(results):
                expected=official[i][width:]
                first_eos=next((j for j,t in enumerate(expected) if t in plan["stops"]),None)
                if first_eos is not None:
                    expected=expected[:first_eos+1]
                if answer!=expected:
                    raise ValueError("Custom native cache stepping disagreed with official greedy prefix")
            if any(results[i]!=results[order.index((j,ARMS[0]))] for i,(j,_) in enumerate(order)):
                raise ValueError("The four arms disagreed before activation alignment began")
        if all(ended):
            break
        next_ids=[token if not ended[i] else pad for i,token in enumerate(next_ids)]
        ids=torch.tensor(next_ids,device=device)[:,None]
        next_mask=torch.tensor([not flag for flag in ended],device=device,dtype=mask.dtype)[:,None]
        mask=torch.cat([mask,next_mask],dim=1)
    by_case=[{"id":q["id"],"arms":{}, "official_initial_prefix_exact":True} for q in questions]
    for i,(j,role) in enumerate(order):
        q=questions[j]
        score=PILOT.TRIAL.score(tok,q,results[i])
        by_case[j]["arms"][role]={"score":score,"intervention":stats[i]}
    return by_case


def pairs(plan,gpu):
    groups=[plan["cases"][i:i+2] for i in range(0,len(plan["cases"]),2)]
    return groups[plan["gpus"].index(gpu)::len(plan["gpus"])]


@torch.inference_mode()
def run(plan,gpu):
    file=REPORT/f"gpu{gpu}.json"
    if file.exists():
        verify(LOCK,PILOT.READ(file)["protocol_sha256"])
        return
    started=monotonic()
    observations=[]
    with PILOT.graft.prior.gpu_lease(gpu) as device:
        student,tok=PILOT.graft.prior.model({"models":{"student":plan["student"]}},"student",device)
        teacher,_=PILOT.TRIAL.PANEL.open_role({"models":{"math31":plan["teacher"]}},"math31",device)
        with olmo_layer_rope(student),olmo_layer_rope(teacher):
            for pair in pairs(plan,gpu):
                rows=batch_decode(student,teacher,tok,plan,pair)
                observations.extend(rows)
                write_json(WORK/f"gpu{gpu}_partial.json",{"protocol_sha256":sha(LOCK),"rows":observations})
                for row in rows:
                    print(gpu,row["id"],{arm:(PILOT.status(v["score"]),len(PILOT.all_tokens(v["score"])),
                                             v["intervention"]["changed"])
                                         for arm,v in row["arms"].items()},round(monotonic()-started,1),flush=True)
    raw=WORK/f"gpu{gpu}_raw.json"
    write_json(raw,{"protocol_sha256":sha(LOCK),"gpu":gpu,"rows":observations})
    write_json(file,{"protocol_sha256":sha(LOCK),"raw_sha256":sha(raw),"gpu":gpu,"rows":[
        r|{"arms":{role:v|{"score":PILOT.brief(v["score"])} for role,v in r["arms"].items()}}
        for r in observations]})


def summary(plan):
    out=REPORT/"paired.json"
    if out.exists():
        verify(LOCK,PILOT.READ(out)["protocol_sha256"])
        return
    indexed={}
    pins={}
    for gpu in plan["gpus"]:
        path=REPORT/f"gpu{gpu}.json"
        log=PILOT.READ(path)
        verify(LOCK,log["protocol_sha256"])
        verify(WORK/f"gpu{gpu}_raw.json",log["raw_sha256"])
        if [q["id"] for group in pairs(plan,gpu) for q in group]!=[r["id"] for r in log["rows"]]:
            raise ValueError("Matched case assignment changed")
        indexed.update({r["id"]:r for r in log["rows"]})
        pins[str(path)]=sha(path)
    rows=[indexed[q["id"]] for q in plan["cases"]]
    solo=[r["id"] for r in rows if r["arms"]["aligned"]["score"]["strict"] and not any(
        r["arms"][arm]["score"]["strict"] for arm in ("native","lag","cross_case"))]
    summary={"protocol_sha256":sha(LOCK),"pins":pins,"n":len(rows),"aligned_only_strict":solo,
             "arm_counts":{role:Counter(r["arms"][role]["score"]["status"] for r in rows) for role in ARMS},
             "arm_cumulative_tokens":{role:sum(r["arms"][role]["score"]["tokens"] for r in rows) for role in ARMS},
             "paired":{control:{"aligned_only":[r["id"] for r in rows if r["arms"]["aligned"]["score"]["strict"]
                                                and not r["arms"][control]["score"]["strict"]],
                                 "control_only":[r["id"] for r in rows if r["arms"][control]["score"]["strict"]
                                                 and not r["arms"]["aligned"]["score"]["strict"]]}
                       for control in ARMS if control!="aligned"},
             "independent_opened":False,"rows":rows}
    write_json(out,summary)
    print("path summary",sha(out),summary["arm_counts"],summary["arm_cumulative_tokens"],solo,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run","summary"))
    p.add_argument("--gpu",type=int,choices=(1,2),default=2)
    args=p.parse_args()
    config=freeze()
    if args.stage=="run":
        run(config,args.gpu)
    elif args.stage=="summary":
        summary(config)
