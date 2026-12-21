"""Verify guarded BF16 ordering weights, then open independent evaluations."""

import argparse
import pathlib

import numpy as np
import torch
from drydistill import generation
from tokenizers import Tokenizer

from scripts import compile_olmo31_sorting_balanced_rows as candidate
from scripts import olmo31_sorting_context_guard_cases as fixture
from scripts.ifeval_run import sha,verify,write_json


study,guard = candidate.study,candidate.guard
REPORT,WORK = guard.REPORT,guard.WORK
LOCK = REPORT/"independent_protocol.json"
CASES = WORK/"independent_ordering_cases.json"
COLD = REPORT/"balanced_cold_source.json"
ROLES = (candidate.ROLE,"paired_column","fixed_masked","code31","math31")


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    guard.freeze()
    plan = study.freeze()
    tok = Tokenizer.from_file(str(pathlib.Path(plan["models"]["fixed_masked"]["path"])/"tokenizer.json"))
    rows = fixture.cohort()
    old = {q["function"] for split in ("source","holdout") for q in study.cases(plan,split)}
    if len(rows)!=16 or len({q["family"] for q in rows})!=8 or old&{q["function"] for q in rows}:
        raise ValueError("New functions are not independent of the preceding sorting study")
    for q in rows:
        prefix = study.FENCE+q["prefix"]
        for key,want in (("right",True),("foil",False)):
            passed,_ = study.SCORER(q,prefix+q[key]+"\n"+chr(96)*3)
            if passed!=want:
                raise ValueError(f"Executed sorting semantics do not distinguish {q['id']}")
        q["prompt"] = study.original.prior.code_prompt(q)+"\n"+prefix
        q["input_ids"] = tok.encode(q["prompt"],add_special_tokens=False).ids
    write_json(CASES,rows)
    refs = (pathlib.Path(__file__),pathlib.Path(fixture.__file__),CASES,guard.LOCK,study.LOCK)
    lock = {"pins":{str(p):sha(p) for p in refs},"shapes":plan["shapes"],"cap":plan["cap"],
            "scope":"Freeze fresh traversal families before the physical fit is scored. The source gate "
                    "requires every original source success and all 32 neutral training trajectories to "
                    "be retained. Only then open eight new function pairs and the disjoint MBPP canaries."}
    write_json(LOCK,lock)
    return lock


def models():
    original, _ = guard.sorting.frozen_candidate()
    proof = study.leases.pinned(candidate.PROOF)
    if not proof["passed"]:
        raise ValueError("The balanced-row numerical source gate did not pass")
    return original | {"models":original["models"] | {candidate.ROLE:proof["model"]}}


def cold(gpu):
    if COLD.exists():
        return study.leases.pinned(COLD)
    plan = models()
    rules = freeze()
    native = guard.freeze()
    history = study.leases.pinned(REPORT/"fit_activations.json")
    old = study.leases.pinned(guard.sorting.CHECK)["results"]["paired_column"]["rows"]
    source = study.cases(plan,"source")
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net,tok = study.open_role(plan,candidate.ROLE,device)
        by_shape = {}
        retained = True
        for shape in rules["shapes"]:
            rows,_ = study.generate(net,tok,source,plan,shape)
            by_shape[str(shape)] = rows
            for a,b in zip(old[str(shape)],rows,strict=True):
                if a["id"]!=b["id"]:
                    raise ValueError("Source case identity drift")
                if a["strict"] and not b["strict"]:
                    retained = False
        replay,_,_ = guard.generate(net,tok,guard.cases(native,"fit"),native,plan["stops"])
    same = {a["id"]:a["tokens"]==b["tokens"] and a["natural_eos"]==b["natural_eos"]
            for a,b in zip(history["rows"],replay,strict=True)}
    payload = {"pins":{str(p):sha(p) for p in (LOCK,candidate.PROOF,guard.LOCK,REPORT/"fit_activations.json",
                                               guard.sorting.CHECK)},
               "passed":retained and all(same.values()),"source_retained":retained,"neutral_exact":same,
               "source":by_shape,"neutral":replay,"gpu":gpu}
    write_json(COLD,payload)
    print("cold preserved",retained,sum(same.values()),"/",len(same),flush=True)
    return payload


def evaluate(role,suite,gpu):
    plan = models()
    locked = freeze()
    if not study.leases.pinned(COLD)["passed"]:
        raise ValueError("The cold native gate requires exact neutral training replay")
    native = guard.freeze()
    params = native
    if suite=="fresh":
        records = study.READ(CASES)
    elif suite=="canary":
        records = guard.cases(native,"canary")
    else:
        prior = study.leases.pinned(study.REPORT/"humaneval_guard_protocol.json")
        records = generation.load_rows("humaneval")
        if [q["id"] for q in records]!=prior["case_ids"]:
            raise ValueError("HumanEval input identities changed")
        params = native | {"batch":prior["batch"],"cap":prior["cap"]}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net,tok = study.open_role(plan,role,device)
        if suite=="fresh":
            rows = {}
            for shape in locked["shapes"]:
                rows[str(shape)],_ = study.generate(net,tok,records,plan,shape)
                print(role,suite,shape,guard.sorting.counts(rows[str(shape)]),flush=True)
        else:
            if suite=="human":
                records = [q | {"category":"code","input_ids":tok.encode(q["question"],add_special_tokens=False).ids}
                           for q in records]
            rows,_,_ = guard.generate(net,tok,records,params,plan["stops"])
            print(role,suite,"correct",sum(r["correct"] for r in rows),"strict",sum(r["strict"] for r in rows),flush=True)
    references = [LOCK,COLD,candidate.PROOF]
    if suite=="human":
        references.append(study.REPORT/"humaneval_guard_protocol.json")
    if suite=="canary":
        references.append(pathlib.Path(native["cases"]["canary"]["case_path"]))
    write_json(REPORT/f"{role}_{suite}.json",{"pins":{str(p):sha(p) for p in references},
                                             "rows":rows,"role":role,"suite":suite,"gpu":gpu})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","cold","fresh","canary","human"))
    cli.add_argument("--role",choices=ROLES,default=candidate.ROLE)
    cli.add_argument("--gpu",type=int,default=7)
    args = cli.parse_args()
    if args.stage=="freeze":
        print(freeze(),flush=True)
    elif args.stage=="cold":
        cold(args.gpu)
    else:
        evaluate(args.role,args.stage,args.gpu)
