"""Test the actual payload and order errors found in the revealed calibration suite."""

from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo3_residue_marker_forks as forks
from scripts.ifeval_run import sha, write_json


study, prior = forks.study, forks.prior
LOCK, OUTCOME = (study.REPORT/f"{n}.json" for n in ("operation_protocol","operation_forks"))
EDITS = {
    "neighbor_jump_weight": ("total += score ** 2","total += right ** 2"),
    "span_difference_indices": ("return result","return sorted(result)"),
}


def freeze(plan, records, sealed):
    if LOCK.exists():
        return prior.pinned(LOCK)
    tokenizer = Tokenizer.from_file(str(Path(plan["models"][study.STUDENT]["path"])/"tokenizer.json"))
    check = study.panel.runner.source.panel.program_score
    events = {}
    for i, case in enumerate(records):
        if case["stratum"] != "wrapped" or case["pair"] not in EDITS:
            continue
        before, after = EDITS[case["pair"]]
        events[case["id"]] = {}
        for shape, (raw, _) in zip((4,1),sealed,strict=True):
            row = raw[i]
            text = tokenizer.decode(row["tokens"],skip_special_tokens=False)
            if row["id"] != case["id"] or row["strict"] or text.count(before) != 1:
                raise ValueError("The calibration operation witness changed")
            edited = text.replace(before,after)
            if not check(case,edited)[0]:
                raise ValueError("The minimal operation change did not meet the real program assertions")
            tokens = forks.census.retokenized_tail(tokenizer,row["tokens"],edited)
            offset = next(j for j,(a,b) in enumerate(zip(row["tokens"],tokens)) if a!=b)
            start = i-i%shape
            events[case["id"]][str(shape)] = {"offset":offset,"prefix":row["tokens"][:offset],
                                            "target":tokens[offset],"native":row["tokens"][offset],
                                            "lane":i-start,"batch":records[start:start+shape]}
    if len(events) != len(EDITS):
        raise ValueError("Expected the two independently executable calibration repairs")
    files = (Path(__file__),Path(forks.__file__),study.LOCK,*(r for _,r in sealed))
    frozen = {"pins":{str(f):sha(f) for f in files},"gpu":7,"edits":EDITS,"events":events,
              "scope":"Operation choices authored after seeing native development failures, then frozen before "
                      "any local generation. These two non-residue targets do not tune the independent holdout."}
    write_json(LOCK,frozen)
    return frozen


@torch.inference_mode()
def run():
    plan, records, sealed = forks.inventory("source")
    frozen = freeze(plan,records,sealed)
    results = {}
    with prior.gpu_lease(frozen["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok = prior.model(plan,study.STUDENT,device)
        for label, events in frozen["events"].items():
            results[label] = {}
            for shape,(rows,_) in zip((4,1),sealed,strict=True):
                event = events[str(shape)]
                spec = {"id":label,"batch":event["batch"],"lane":event["lane"]}
                data = forks.interventions(net,tok,plan,spec,event,shape,{r["id"]:r for r in rows})
                results[label][str(shape)] = data
                print(label,shape,data["gap"],data["rank"],
                      {k:(bool(data[k]["forced_steps"]),data[k]["strict"]) for k in ("wrap","foil") if k in data},
                      flush=True)
    write_json(OUTCOME,{"pins":{str(LOCK):sha(LOCK)},"results":results})


if __name__ == "__main__":
    run()
