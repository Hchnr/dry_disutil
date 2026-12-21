"""Read out the source-frozen question-role pairs with natural BF16 generations."""

import argparse
from pathlib import Path

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_role_pair_geometry as study
from scripts.ifeval_run import sha, verify, write_json

REPORT = study.REPORT / "native_held"
LOCK, OUT = REPORT / "protocol.json", REPORT / "paired.json"


def freeze():
    if LOCK.exists():
        plan = study.data.read(LOCK)
        for f,digest in plan["pins"].items():
            verify(Path(f),digest)
        return plan
    raw = study.freeze()
    source = study.data.read(study.SOURCE_GATE)
    verify(study.LOCK,source["protocol_sha256"])
    if source["static_candidate_eligible"]:
        raise ValueError("Complete the source-qualified candidate decision before scoring")
    checks = [Path(__file__),study.LOCK,study.SOURCE_GATE]
    record = {"pins":{str(f):sha(f) for f in checks},"cap":raw["cap"],"batch":raw["batch"],"stops":raw["stops"],
              "scope":"The original held prompts and 64-token cap were frozen before source inference. Reuse "
                      "their exact digit-slot context with ordinary native BF16 greedy generation. Score both "
                      "main question roles and the same-role rewording; preserve the original order. No "
                      "static candidate was admitted. No treatment or outcome-based case selection."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,record)
    return record


@torch.inference_mode()
def run(plan,gpu):
    original = study.freeze()
    rows = study.records(original,"holdout")
    for role in study.MODELS:
        path = REPORT/f"{role}.json"
        if path.exists():
            verify(LOCK,study.data.read(path)["protocol_sha256"])
            continue
        results = []
        with study.BASE.models.leases.gpu_lease(gpu) as device:
            model,tok = study.BASE.models.open_role(original,role,device)
            with olmo_layer_rope(model):
                for i in range(0,len(rows),plan["batch"]):
                    batch = rows[i:i+plan["batch"]]
                    results.extend(study.TRIAL.run_batch(model,tok,batch,plan))
            del model
        write_json(path,{"protocol_sha256":sha(LOCK),"role":role,"gpu":gpu,"rows":results})
        print("natural held role",role,len(results),flush=True)


def summarize():
    original = study.freeze()
    order = [q["id"] for q in study.records(original,"holdout")]
    metrics, paired, sources = {}, {}, {}
    for role in study.MODELS:
        path = REPORT/f"{role}.json"
        receipt = study.data.read(path)
        verify(LOCK,receipt["protocol_sha256"])
        raw = receipt["rows"]
        if [r["id"] for r in raw]!=order:
            raise ValueError("The ordered held table was altered")
        ordered = [r|{"pair_id":r["id"].rsplit("/",1)[0],"role":r["id"].rsplit("/",1)[1]} for r in raw]
        groups = study.pairs(ordered)
        paired[role] = sorted(key for key,arms in groups.items() if arms["base"]["strict"] and arms["net"]["strict"])
        metrics[role] = {
            k:{"strict":sum(q["strict"] for q in ordered if q["role"]==k),
               "parsed_correct":sum(q["correct"] for q in ordered if q["role"]==k),
               "eos":sum(q["terminal"] is not None for q in ordered if q["role"]==k)}
            for k in study.QUERIES
        }
        metrics[role]["both_roles"] = len(paired[role])
        sources[role] = sha(path)
    base = set(paired["fixed_masked"])
    comparisons = {role:{"gains":sorted(set(ids)-base),"losses":sorted(base-set(ids))}
                   for role,ids in paired.items() if role!="fixed_masked"}
    result = {"protocol_sha256":sha(LOCK),"raw_sha256":sources,"n_pairs":len(original["splits"]["holdout"]),
              "metrics":metrics,"paired_role_ids":paired,"against_fixed_pairs":comparisons}
    write_json(OUT,result)
    print(result,flush=True)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("run","summarize"))
    parser.add_argument("--gpu",type=int,default=2)
    args=parser.parse_args()
    p=freeze()
    if args.stage=="run":
        run(p,args.gpu)
    summarize()
