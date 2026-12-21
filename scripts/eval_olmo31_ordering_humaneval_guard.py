"""Check the one-row weight change on the original complete HumanEval tasks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import GenerationConfig

from drydistill import generation
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_ordering_slot_transport as transport
from scripts.ifeval_run import sha,verify,write_json


study = transport.study
FORMAL = study.FORMAL/"formal_protocol.json"
DATA = Path("data/diagnostics/humaneval.jsonl")
LOCK = study.REPORT/"humaneval_guard_protocol.json"


def freeze(plan):
    transport.paired(plan)
    existing = study.READ(FORMAL)
    rows = generation.load_rows("humaneval")
    if len(rows)!=164 or [r["id"] for r in rows]!=existing["expected_ids"]["humaneval"]:
        raise ValueError("HumanEval schedule changed from the original 164 tasks")
    if LOCK.exists():
        return study.leases.pinned(LOCK),rows
    files = (Path(__file__),Path(generation.__file__),DATA,FORMAL,transport.CANDIDATE,transport.CHECK)
    frozen = {"pins":{str(p):sha(p) for p in files},"batch":existing["settings"]["batch"],
              "cap":existing["settings"]["config"]["human"]["max_new"],"tokens_stopping":plan["stops"],
              "roles":list(transport.ARMS),"case_ids":[r["id"] for r in rows],
              "scope":"Existing complete HumanEval code regression, common native BF16 generation and paired "
                      "original execution scoring. These cases were not used to fit the ordering checkpoint."}
    write_json(LOCK,frozen)
    return frozen,rows


@torch.inference_mode()
def run(role,gpu):
    plan,_ = transport.frozen_candidate()
    locked,rows = freeze(plan)
    done = study.REPORT/f"{role}_humaneval_guard.json"
    if done.exists():
        return study.leases.pinned(done)
    output = []
    steps = locked["batch"]
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        model, tok = study.open_role(plan,role,device)
        pad = model.config.pad_token_id
        stops = set(locked["tokens_stopping"])
        control = GenerationConfig(max_new_tokens=locked["cap"],pad_token_id=pad,eos_token_id=sorted(stops),
                                   do_sample=False,use_cache=True)
        with olmo_layer_rope(model):
            for start in range(0,len(rows),steps):
                batch = rows[start:start+steps]
                enc = [tok.encode(q["question"],add_special_tokens=False).ids for q in batch]
                width = max(map(len,enc))
                ids = [[pad]*(width-len(seq))+seq for seq in enc]
                mask = [[0]*(width-len(seq))+[1]*len(seq) for seq in enc]
                inference = model.generate(input_ids=torch.tensor(ids,device=device),
                                           attention_mask=torch.tensor(mask,device=device),
                                           generation_config=control).tolist()
                for case,seq,prefix in zip(batch,inference,ids,strict=True):
                    if seq[:width]!=prefix:
                        raise ValueError("Native HumanEval changed the original prompt")
                    suffix = seq[width:]
                    end = next((i for i,t in enumerate(suffix) if t in stops),None)
                    text = tok.decode(suffix[:end],skip_special_tokens=False)
                    score = generation.score(case,text)
                    output.append({"id":case["id"],"correct":bool(score["correct"]),"eos":end is not None,
                                   "score":score["verdict"],"tokens":suffix[:end]})
                print(role,"HumanEval",len(output),sum(r["correct"] for r in output),flush=True)
    write_json(done,{"pins":{str(LOCK):sha(LOCK)},"role":role,"gpu":gpu,"rows":output})


def report():
    plan,_ = transport.frozen_candidate()
    locked,_ = freeze(plan)
    files = [study.REPORT/f"{role}_humaneval_guard.json" for role in locked["roles"]]
    rows = [study.leases.pinned(p)["rows"] for p in files]
    if any([r["id"] for r in block]!=locked["case_ids"] for block in rows):
        raise ValueError("Paired HumanEval cases changed")
    resamples = np.random.default_rng(2026122109).integers(164,size=(20000,164))
    result = {}
    for metric in ("correct","strict"):
        each = np.array([[q["correct"] and (metric=="correct" or q["eos"]) for q in block] for block in rows])
        draws = each[:,resamples].mean(axis=-1)
        point = each.mean(axis=-1)
        values = {role:{"count":int(each[i].sum()),
                        "paired_delta_points":float(100*(point[0]-point[i])),
                        "ci95_points":(100*np.quantile(draws[0]-draws[i],[.025,.975])).tolist()}
                  for i,role in enumerate(locked["roles"])}
        values["best_complete_teacher"] = {
            "paired_delta_points":float(100*(point[0]-point[-2:].max())),
            "ci95_points":(100*np.quantile(draws[0]-draws[-2:].max(axis=0),[.025,.975])).tolist()}
        result[metric] = values
    write_json(study.REPORT/"humaneval_guard_summary.json",
               {"pins":{str(p):sha(p) for p in (LOCK,*files)},"results":result})
    print(result,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","report",*transport.ARMS))
    cli.add_argument("--gpu",type=int,default=0)
    args = cli.parse_args()
    if args.stage=="freeze":
        plan,_ = transport.frozen_candidate()
        print(freeze(plan)[0]["scope"],flush=True)
    elif args.stage=="report":
        report()
    else:
        run(args.stage,args.gpu)
