"""Test one native token restoration on held HumanEval regressions after fitting."""

import argparse
from pathlib import Path

import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill import generation
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_sorting_readout_metric as e
from scripts.ifeval_run import sha, write_json


REPORT = e.REPORT / "posthoc_first_branch"
LOCK = REPORT / "protocol.json"


def freeze():
    if LOCK.exists():
        return e.study.leases.pinned(LOCK)
    new, old = e.REPORT / f"{e.fitted.ROLE}_human.json", e.control.REPORT / f"{e.fitted.previous.ROLE}_human.json"
    moved, ordinary = (e.study.leases.pinned(p)["rows"]["whole"] for p in (new, old))
    records = []
    for a,b in zip(moved, ordinary, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Original paired prompt orders differ")
        if a["correct"] or not b["correct"]:
            continue
        first = next((i for i,(x,y) in enumerate(zip(a["tokens"],b["tokens"])) if x!=y),None)
        if first is None:
            continue
        records.append({"id":a["id"],"step":first,"history":a["tokens"][:first],
                        "protected_action":a["tokens"][first],"ordinary_action":b["tokens"][first]})
    REPORT.mkdir(exist_ok=True)
    result = {"pins":{str(p):sha(p) for p in (Path(__file__),e.LOCK,e.fitted.OUT,new,old)},
              "targets":records,
              "scope":"Post hoc on regressions from the original paired HumanEval scores. Force only one "
                      "first-divergence token from the real correct ordinary continuation, then free-run "
                      "native B24. An equal-count different native alternative is the foil. No fitting, "
                      "model selection or independent quality claim uses this diagnostic."}
    write_json(LOCK,result)
    return result


class FirstBranch(LogitsProcessor):
    def __init__(self, width, targets, mode):
        self.width, self.targets, self.mode = width, targets, mode
        self.observed = {}

    def __call__(self, ids, scores):
        step = ids.shape[1] - self.width
        for lane, target in self.targets.items():
            if target["step"] != step:
                continue
            if ids[lane,self.width:].tolist()!=target["history"]:
                raise ValueError(f"Native first-branch prefix changed in {target['id']}")
            row = scores[lane].float()
            winner=int(row.argmax())
            if winner != target["protected_action"]:
                raise ValueError(f"Native current decision changed in {target['id']}")
            top=row.topk(8).indices.tolist()
            token = target["ordinary_action"] if self.mode=="restore" else next(x for x in top if x not in
                                                                                 (winner,target["ordinary_action"]))
            rank=int((row>row[token]).sum())+1
            self.observed[target["id"]]={"chosen":token,"rank":rank,"gap":float(row[winner]-row[token]),
                                          "incumbent":winner}
            known=scores[lane,token].clone()
            scores[lane].fill_(-torch.inf)
            scores[lane,token]=known
        return scores


@torch.inference_mode()
def run(mode, gpu):
    frozen = freeze()
    path = REPORT / f"{mode}.json"
    if path.exists():
        return e.study.leases.pinned(path)
    shape = e.evaluation_protocol()["human"]
    plan = e.models()
    cases = generation.load_rows("humaneval")
    if [r["id"] for r in cases] != shape["ids"]:
        raise ValueError("Regression panel order changed")
    intended = {r["id"]:r for r in frozen["targets"]}
    outcomes = []
    with e.study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model,tok = e.study.open_role(plan,e.fitted.ROLE,device)
        pad = model.config.pad_token_id
        conf = GenerationConfig(max_new_tokens=shape["cap"],do_sample=False,pad_token_id=pad,
                                eos_token_id=sorted(plan["stops"]),use_cache=True)
        with olmo_layer_rope(model):
            for start in range(0,len(cases),shape["batch"]):
                group=cases[start:start+shape["batch"]]
                lanes={i:intended[q["id"]] for i,q in enumerate(group) if q["id"] in intended}
                if not lanes:
                    continue
                enc=[tok.encode(q["question"],add_special_tokens=False).ids for q in group]
                width=max(map(len,enc))
                ids=torch.tensor([[pad]*(width-len(x))+x for x in enc],device=device)
                mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in enc],device=device)
                branch=FirstBranch(width,lanes,mode)
                generated=model.generate(input_ids=ids,attention_mask=mask,generation_config=conf,
                                         logits_processor=[branch]).tolist()
                if set(branch.observed)!={r["id"] for r in lanes.values()}:
                    raise ValueError("The model did not reach every predeclared intervention")
                for lane,target in lanes.items():
                    tokens=generated[lane][width:]
                    stop=next((i for i,t in enumerate(tokens) if t in plan["stops"]),None)
                    candidate=tok.decode(tokens[:stop],skip_special_tokens=False)
                    tested=generation.score(group[lane],candidate)
                    outcomes.append(target | branch.observed[target["id"]] |
                                    {"correct":bool(tested["correct"]),"strict":bool(tested["correct"]) and stop is not None,
                                     "natural_eos":stop is not None,
                                     "tokens":tokens if stop is None else tokens[:stop+1]})
                print(mode,len(outcomes),"/",len(intended),flush=True)
    payload={"pins":{str(LOCK):sha(LOCK)},"mode":mode,"outcomes":outcomes,"gpu":gpu}
    write_json(path,payload)
    print(mode,[(q["id"],q["correct"],q["rank"],q["gap"]) for q in outcomes],flush=True)
    return payload


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","restore","foil"))
    p.add_argument("--gpu",type=int,default=0)
    args=p.parse_args()
    if args.mode=="freeze":
        print(len(freeze()["targets"]),flush=True)
    else:
        run(args.mode,args.gpu)
