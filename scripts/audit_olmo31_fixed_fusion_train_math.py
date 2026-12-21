"""Compare native fixed fusion and complete teachers on new author-training arithmetic."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json
import re
from time import monotonic

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_graft_native_arithmetic_pivots as prior
from scripts import eval_olmo31_gsm_train_blind128 as author
from scripts import eval_olmo31_ordering_slot as models
from scripts.ifeval_run import sha, verify, write_json


FORMAL = models.FORMAL
REPORT = FORMAL/"train_math_native_witness"
WORK = models.WORK.parent/REPORT.name
LOCK = REPORT/"protocol.json"
OUT = REPORT/"paired.json"
ROLES = ("fixed_masked","math31","code31")
SOURCE = Path("data/diagnostics/gsm8k_author_train.jsonl")
PARENT = FORMAL/"fixed_masked.json"
TEACHERS = Path("reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/protocol.json")
OLDER = FORMAL/"premature_rate_train"/"blind128"/"protocol.json"
CAP,BATCH,QUOTA = 1024,6,24
ATOM = re.compile(r"^(-?\d+(?:\.\d+)?)([+*/-])(-?\d+(?:\.\d+)?)$")
PREFIX = "Solve the following math problem step by step. Give only the exact value on the last line in the form Answer: <number>.\n\n"


def norm(text):
    return " ".join(re.findall(r"[a-z]+|[0-9]+",text.casefold()))


def template(text):
    return re.sub(r"[0-9]+","N",norm(text))


def old_inventory(previous):
    # Input-only donor inventories. No evaluation labels or trajectories are needed for train exclusion.
    sources = [OLDER]
    author_root = Path("reports/delta_geometry")
    sources.extend(p for p in author_root.rglob("protocol.json") if
                   ("author_train" in "/".join(p.parts) or "gsm_train" in "/".join(p.parts)
                    or "blind128" in "/".join(p.parts) or "short_math_action_transfer" in p.parts))
    known = set(previous["excluded_registered_author_indices"])
    questions = set()
    paths = sorted(set(sources))

    def ingest(value):
        if isinstance(value,dict):
            index = value.get("author_row_index")
            text = value.get("question")
            if type(index) is int:
                known.add(index)
            if isinstance(text,str):
                questions.add(template(text))
            for child in value.values():
                if isinstance(child,(dict,list)):
                    ingest(child)
        elif isinstance(value,list):
            for child in value:
                ingest(child)

    for p in paths:
        ingest(prior.READ(p))
    return known,questions,paths


def bind_roles():
    base = prior.READ(PARENT)
    all_roles = prior.READ(TEACHERS)["models"]
    return {"fixed_masked":base,"math31":all_roles["math31"],"code31":all_roles["code31"]}


def freeze():
    if LOCK.exists():
        plan = prior.READ(LOCK)
        for p,digest in plan["pins"].items():
            verify(Path(p),digest)
        return plan
    previous = prior.READ(OLDER)
    verify(SOURCE,author.rate.older.seed.TRAIN_SHA)
    occupied,prior_templates,history_paths = old_inventory(previous)
    registry = bind_roles()
    tokens = {r:Tokenizer.from_file(str(Path(spec["path"])/"tokenizer.json")) for r,spec in registry.items()}
    for role,spec in registry.items():
        verify(Path(spec["path"])/"tokenizer.json",spec["tokenizer_sha256"])
    candidate = []
    counts=Counter()
    data=[json.loads(line) for line in SOURCE.read_text().splitlines()]
    if len(data)!=7473:
        raise ValueError("Unexpected GSM8K author train inventory")
    for index,row in enumerate(data):
        text=row["question"]
        if index in occupied or template(text) in prior_templates:
            counts["existing_author_protocol_or_template"]+=1
            continue
        rational=row["answer"].rsplit("####",1)
        if len(rational)!=2:
            counts["no_literal_gold"]+=1
            continue
        try:
            gold=str(Fraction(rational[1].strip().replace(",","")))
        except ValueError:
            counts["unaligned_literal_gold"]+=1
            continue
        steps=author.verified_steps(rational[0])
        if len(steps)<5:
            counts["insufficient_verified_steps"]+=1
            continue
        simple=[]
        for expr,target in steps.items():
            parsed=ATOM.fullmatch(expr)
            if parsed is None:
                continue
            a,op,b=parsed.groups()
            simple.append([str(Fraction(a)),op,str(Fraction(b)),target])
        if len(simple)<4:
            counts["insufficient_literal_binary_steps"]+=1
            continue
        families=({step[1] for step in simple})
        family="division" if "/" in families else "multiplication" if "*" in families else "additive"
        prompt=PREFIX+text.strip()+"\n\nSolution:\n"
        ids=tokens["fixed_masked"].encode(prompt,add_special_tokens=False).ids
        if len(ids)>220 or any(t.encode(prompt,add_special_tokens=False).ids!=ids for t in tokens.values()):
            counts["incompatible_or_large_prompt"]+=1
            continue
        candidate.append({"id":f"gsm8k-author-train-{index}","author_row_index":index,"family":family,
                          "question":text,"gold":gold,"input_ids":ids,"verified_author_steps":simple,
                          "source_step_count":len(steps)})
    selected=[]
    for family in ("division","multiplication","additive"):
        cohort=sorted((q for q in candidate if q["family"]==family),
                      key=lambda q:(-q["source_step_count"],sha256(f"fixed-fusion-native-witness-v1/{q['id']}".encode()).digest()))
        seen=set()
        for q in cohort:
            t=template(q["question"])
            if t in seen:
                continue
            selected.append(q)
            seen.add(t)
            if len(seen)==QUOTA//3:
                break
        if len(seen)!=QUOTA//3:
            raise ValueError(f"Too few author-verified {family} cases")
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    pins = {SOURCE,PARENT,TEACHERS,OLDER,Path(__file__),Path(author.__file__),Path(models.__file__),*history_paths}
    pins.update(Path(spec["path"])/"tokenizer.json" for spec in registry.values())
    config={"pins":{str(p):sha(p) for p in sorted(pins)},"models":registry,"cap":CAP,"batch":BATCH,
            "stops":prior.TRIAL.bench.STOPS,"cases":selected,"training_only":True,"sealed_untouched":True,
            "prior_registered_archival_author_ids":len(occupied),"prior_template_count":len(prior_templates),
            "eligible_by_family":Counter(q["family"] for q in candidate),"excluded":counts,
            "scope":"New official GSM8K author-train inputs only. Exclude known prior author indices and normalized "
                    "number templates from locked author and short-arithmetic registrations. Take exactly eight "
                    "per calculation family, highest independent author equation counts then fixed salted hash. "
                    "Do not read any old test score or use donor native outcomes for selection. Compare actual "
                    "greedy BF16 SDPA fixed fusion, Math3.1, and Code3.1 with identical input IDs and EOS/cap."}
    write_json(LOCK,config)
    print("new authors frozen",len(selected),sha(LOCK),config["eligible_by_family"],flush=True)
    return config


@torch.inference_mode()
def run(plan,role,gpu):
    path=REPORT/f"{role}.json"
    if path.exists():
        verify(LOCK,prior.READ(path)["protocol_sha256"])
        return
    started=monotonic()
    rows=[]
    with models.leases.gpu_lease(gpu) as device:
        model,tok=models.open_role(plan,role,device)
        if sum(p.numel() for p in model.parameters())!=models.PARAMS or model.dtype!=torch.bfloat16:
            raise ValueError("Unexpected physical native model")
        with olmo_layer_rope(model):
            for start in range(0,len(plan["cases"]),plan["batch"]):
                cases=plan["cases"][start:start+plan["batch"]]
                scores=prior.TRIAL.run_batch(model,tok,cases,plan)
                rows.extend(scores)
                print(role,len(rows),Counter(prior.status(r) for r in rows),round(monotonic()-started,1),flush=True)
    file=WORK/f"{role}_raw.json"
    write_json(file,{"protocol_sha256":sha(LOCK),"role":role,"gpu":gpu,"rows":rows})
    write_json(path,{"protocol_sha256":sha(LOCK),"raw_sha256":sha(file),"role":role,"gpu":gpu,
                     "rows":[{"id":r["id"],**prior.brief(r)} for r in rows]})


def raw_rows(role):
    receipt=prior.READ(REPORT/f"{role}.json")
    path=WORK/f"{role}_raw.json"
    verify(LOCK,receipt["protocol_sha256"])
    verify(path,receipt["raw_sha256"])
    data=prior.READ(path)
    if data["role"]!=role:
        raise ValueError("Model identity changed at release")
    return data["rows"]


def summary(plan):
    if OUT.exists():
        verify(LOCK,prior.READ(OUT)["protocol_sha256"])
        return
    joined={role:raw_rows(role) for role in ROLES}
    order=[q["id"] for q in plan["cases"]]
    if any([r["id"] for r in rows]!=order for rows in joined.values()):
        raise ValueError("Native cohort order changed")
    constrained=[]
    for i,q in enumerate(plan["cases"]):
        outcomes={role:prior.brief(rows[i]) for role,rows in joined.items()}
        constrained.append({"id":q["id"],"family":q["family"],"outcomes":outcomes,
                            "strict_teachers":[r for r in ROLES[1:] if outcomes[r]["strict"]],
                            "receiver_strict":outcomes["fixed_masked"]["strict"]})
    totals={r:Counter(prior.status(z) for z in rows) for r,rows in joined.items()}
    costs={r:sum(len(prior.all_tokens(x)) for x in rows) for r,rows in joined.items()}
    paired={r:{"fusion_only":[x["id"] for x in constrained if x["receiver_strict"] and r not in x["strict_teachers"]],
               "teacher_only":[x["id"] for x in constrained if not x["receiver_strict"] and r in x["strict_teachers"]]}
            for r in ROLES[1:]}
    write_json(OUT,{"protocol_sha256":sha(LOCK),"pins":{r:sha(REPORT/f"{r}.json") for r in ROLES},
                    "native_counts":totals,"token_cost":costs,"paired":paired,
                    "cases":constrained,"sealed_untouched":True})
    print("paired",sha(OUT),totals,costs,paired,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run","summary"))
    p.add_argument("--role",choices=ROLES,default="fixed_masked")
    p.add_argument("--gpu",choices=(1,2),type=int,default=2)
    a=p.parse_args()
    plan=freeze()
    if a.stage=="run":
        run(plan,a.role,a.gpu)
    elif a.stage=="summary":
        summary(plan)
