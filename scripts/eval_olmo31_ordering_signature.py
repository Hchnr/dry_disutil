"""Evaluate complete algorithms under the repository's HumanEval continuation format."""

import argparse
from pathlib import Path

import torch
from drydistill import generation
from tokenizers import Tokenizer

from scripts import eval_olmo31_ordering_without_prefix as natural
from scripts.ifeval_run import sha,write_json


study,transport = natural.study,natural.transport
LOCK = study.REPORT/"signature_protocol.json"
CASES = study.WORK/"signature_holdout.json"


def freeze(plan):
    _, records = natural.freeze(plan)
    if LOCK.exists():
        return study.leases.pinned(LOCK),study.READ(CASES)
    tokenizers = [Tokenizer.from_file(str(Path(model["path"])/"tokenizer.json"))
                  for model in plan["models"].values()]
    result = []
    for case in records:
        statement = " ".join(case["question"].split())
        prompt = case["heading"]+"\n"+'    """'+statement+'"""\n'
        variants = [tok.encode(prompt,add_special_tokens=False).ids for tok in tokenizers]
        if any(value!=variants[0] for value in variants[1:]):
            raise ValueError("Signature prompts do not share genuine token IDs")
        result.append(case | {"task":"humaneval","question":prompt,"prompt":prompt,"input_ids":variants[0]})
    write_json(CASES,result)
    lock = {"pins":{str(p):sha(p) for p in (Path(__file__),Path(generation.__file__),natural.LOCK,CASES)},
            "batch":4,"cap":384,"scope":"Whole-function HumanEval style continuation with only signature and "
                     "docstring supplied. Same held-out tasks, models, weights, and tests. A scored program and "
                     "actual native EOS are separately reported. No model selection from these outcomes."}
    write_json(LOCK,lock)
    return lock,result


def run(role,gpu):
    plan,_ = transport.frozen_candidate()
    lock,cases = freeze(plan)
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model,tok = study.open_role(plan,role,device)
        decoded = study.original.generate(model,tok,cases,plan | {"batch":lock["batch"],"cap":lock["cap"]})
        rows = []
        for case,row in zip(cases,decoded,strict=True):
            verdict = generation.score(case,tok.decode(row["tokens"],skip_special_tokens=False))
            rows.append({"id":row["id"],"tokens":row["tokens"],"finish":row["finish"],"mode":case["mode"],
                         "correct":bool(verdict["correct"]),"strict":bool(verdict["correct"]) and row["finish"]=="eos",
                         "verdict":verdict["verdict"]})
    counts = {key:{mode:sum(q[key] and q["mode"]==mode for q in rows) for mode in study.fixture.DESCRIPTIONS}
              for key in ("correct","strict")}
    write_json(study.REPORT/f"{role}_signature.json",{"pins":{str(LOCK):sha(LOCK)},"role":role,"gpu":gpu,
                                                   "counts":counts,"rows":rows})
    print(role,counts,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("freeze",*transport.ARMS))
    cli.add_argument("--gpu",type=int,default=5)
    args = cli.parse_args()
    if args.role=="freeze":
        plan,_ = transport.frozen_candidate()
        print(freeze(plan)[0],flush=True)
    else:
        run(args.role,args.gpu)
