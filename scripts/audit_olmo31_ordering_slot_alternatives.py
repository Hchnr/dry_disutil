"""Verify teacher and student second-choice ordering continuations on source pairs."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import LogitsProcessor

from scripts import eval_olmo31_ordering_slot as study
from scripts.ifeval_run import sha, verify, write_json


LOCK = study.REPORT/"alternatives_protocol.json"


def archive(role,shape):
    stem = f"{role}_source_b{shape}"
    receipt = study.REPORT/f"{stem}.json"
    info = study.READ(receipt)
    for path,digest in info["pins"].items():
        verify(Path(path),digest)
    return receipt,{r["id"]:r for r in study.READ(study.WORK/f"{stem}.json")["rows"]}


def gap(row,token):
    target = row["scores"].get(str(token))
    return float("inf") if target is None else row["scores"][str(row["top"][0])]-target


def freeze(plan):
    if LOCK.exists():
        locked = study.READ(LOCK)
        for path,digest in locked["pins"].items():
            verify(Path(path),digest)
        return locked
    model = plan["models"]["fixed_masked"]
    tok = Tokenizer.from_file(str(Path(model["path"])/"tokenizer.json"))
    token, = tok.encode(" sorted",add_special_tokens=False).ids
    source = study.cases(plan,"source")
    twins = {case["family"]:case["id"] for case in source if case["mode"]=="visit"}
    files = {Path(__file__),study.LOCK,study.WORK/"source.json"}
    choices, contrasts = {}, {}
    for role in study.ROLES:
        rows = {}
        for shape in plan["shapes"]:
            receipt, rows[shape] = archive(role,shape)
            files.add(receipt)
        chosen, diffs = [], {}
        for case in source:
            if case["mode"] != "index":
                continue
            name = case["id"]
            opposite = twins[case["family"]]
            data = {}
            admit = True
            for shape,pair in rows.items():
                order, visit = pair[name], pair[opposite]
                a,b = gap(order,token),gap(visit,token)
                rank = order["top"].index(token)+1 if token in order["top"] else None
                data[str(shape)] = {"rank":rank,"order_gap":None if a==float("inf") else a,
                                    "visit_gap":None if b==float("inf") else b}
                admit &= (not order["strict"] and rank is not None and 1<rank<=plan["gate"]["max_rank"]
                          and a<=plan["gate"]["max_margin"] and a<b)
            if admit:
                chosen.append(name)
            diffs[name] = data
        choices[role], contrasts[role] = chosen,diffs
    locked = {"pins":{str(path):sha(path) for path in sorted(files)},"token":token,"choices":choices,
              "contrast":contrasts,"scope":"Use only source responses. Require rank and margin gates at both "
              "batch shapes, with sorted closer to the winner on requested numeric order than its paired visit twin."}
    write_json(LOCK,locked)
    return locked


class Choose(LogitsProcessor):
    def __init__(self,source,chosen,token,plan):
        self.arms = {tuple(q["input_ids"]):q["id"] for q in source if q["id"] in chosen}
        self.width = None
        self.token = token
        self.plan = plan
        self.executed = {}

    def __call__(self,ids,scores):
        width = ids.shape[-1]
        if self.width is not None and width > self.width:
            return scores
        self.width = width
        patched = scores.clone()
        for lane,tokens in enumerate(ids.tolist()):
            name = next((name for seq,name in self.arms.items() if tuple(tokens[-len(seq):])==seq),None)
            if name is None:
                continue
            row = scores[lane]
            distance = float(row.max()-row[self.token])
            order = row.argsort(descending=True,stable=True)[:self.plan["gate"]["max_rank"]].tolist()
            if self.token not in order or distance > self.plan["gate"]["max_margin"]:
                raise ValueError("Alternative crossed a frozen native competition threshold")
            patched[lane].fill_(-torch.inf)
            patched[lane,self.token] = row[self.token]
            self.executed[name] = distance
        return patched


def run(role,gpu):
    plan = study.freeze()
    locked = freeze(plan)
    rows = study.cases(plan,"source")
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model,tok = study.open_role(plan,role,device)
        details = {}
        for shape in plan["shapes"]:
            # Width is set inside each native generation group.
            output, actions = [], {}
            for start in range(0,len(rows),shape):
                group = rows[start:start+shape]
                chooser = Choose(group,locked["choices"][role],locked["token"],plan)
                result,_ = study.generate(model,tok,group,plan,shape,force=chooser)
                output.extend(result)
                actions.update(chooser.executed)
            if set(actions) != set(locked["choices"][role]):
                raise ValueError("A planned alternative was skipped by native generation")
            details[str(shape)] = {"rows":output,"changed":actions}
        filename = study.REPORT/f"{role}_alternatives.json"
        write_json(filename,{"pins":{str(LOCK):sha(LOCK)},"details":details,"gpu":gpu,"role":role})
        print(role,{s:sum(r["strict"] and r["id"] in v["changed"] for r in v["rows"])
                    for s,v in details.items()},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("freeze",*study.ROLES))
    cli.add_argument("--gpu",type=int,default=7)
    args = cli.parse_args()
    if args.role == "freeze":
        print(freeze(study.freeze())["choices"],flush=True)
    else:
        run(args.role,args.gpu)
