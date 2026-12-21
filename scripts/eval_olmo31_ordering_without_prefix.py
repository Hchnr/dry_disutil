"""Cross-check the same frozen functions without an assistant-side Python prefix."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_ordering_slot_transport as transport
from scripts.ifeval_run import sha,write_json


study = transport.study
LOCK = study.REPORT/"natural_holdout_protocol.json"


def freeze(plan):
    transport.paired(plan)
    if LOCK.exists():
        return study.leases.pinned(LOCK),study.READ(study.WORK/"natural_holdout.json")
    tok = Tokenizer.from_file(str(Path(plan["models"]["fixed_masked"]["path"])/"tokenizer.json"))
    recipes = {name:(formula,predicate) for name,formula,predicate in study.fixture.TASKS}
    records = []
    for q in study.cases(plan,"holdout"):
        expression,filtering = recipes[q["family"]]
        ordering = ("Return the resulting index integers from smallest to largest."
                    if q["mode"]=="index" else
                    "Return the indices in priority traversal order, without reordering.")
        item = q | {"question":"Given a list of integers values and an integer threshold, first traverse "
                               "the indices by increasing Python lexicographic key "
                               f"`{expression}`, where i is the zero-based index. Stable ties retain "
                               f"their original order. Select an index if and only if `{filtering}`. {ordering}"}
        prompt = study.original.prior.code_prompt(item)
        records.append(item | {"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids})
    f = study.WORK/"natural_holdout.json"
    write_json(f,records)
    model_lock = transport.LOCK
    locked = {"pins":{str(a):sha(a) for a in (Path(__file__),model_lock,study.LOCK,f)},"batch":4,"cap":256,
              "scope":"Same eight frozen function pairs and all original assertions. Rephrase their formulas "
                      "as a user task and supply no assistant output prefix. Separate stress test, not an "
                      "additional independent holdout sample."}
    write_json(LOCK,locked)
    return locked,records


def run(gpu,roles):
    plan,_ = transport.frozen_candidate()
    lock,records = freeze(plan)
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        for role in roles:
            receipt = study.REPORT/f"{role}_natural_holdout.json"
            if receipt.exists():
                study.leases.pinned(receipt)
                continue
            net,tok = study.open_role(plan,role,device)
            rows = study.original.generate(net,tok,records,plan | {"batch":lock["batch"],"cap":lock["cap"]})
            by = {m:sum(r["strict"] for q,r in zip(records,rows,strict=True) if q["mode"]==m)
                  for m in study.fixture.DESCRIPTIONS}
            write_json(receipt,{"pins":{str(LOCK):sha(LOCK)},"role":role,"gpu":gpu,"counts":by,"rows":rows})
            print(role,"natural",by,flush=True)
            del net
            torch.cuda.empty_cache()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,default=6)
    cli.add_argument("--arm",nargs="+",choices=transport.ARMS,
                     default=("paired_column","matched_mean","fixed_masked"))
    args = cli.parse_args()
    run(args.gpu,tuple(args.arm))
