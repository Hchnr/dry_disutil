"""Pair the independent ordering, MBPP canary, and HumanEval outcomes."""

import numpy as np

from scripts import eval_olmo31_sorting_context_guard as study
from scripts.ifeval_run import sha,write_json


REPORT = study.REPORT
BASE,PRIOR,NEW = "fixed_masked","paired_column",study.candidate.ROLE


def same(a,b):
    return a["tokens"]==b["tokens"] and a["natural_eos"]==b["natural_eos"]


def paired(a,b,draws):
    delta = np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
    return {"delta_pp":float(100*delta.mean()),"ci95_pp":(100*np.quantile(delta[draws].mean(1),[.025,.975])).tolist()}


def matched(block,reference):
    if [q["id"] for q in block]!=[q["id"] for q in reference]:
        raise ValueError("Paired outcome order differs")


def report():
    files = []

    def load(path):
        files.append(path)
        return study.study.leases.pinned(path)

    cold = load(study.COLD)
    if not cold["passed"]:
        raise ValueError("No held-out report before cold source admission")
    fresh = {role:load(REPORT/f"{role}_fresh.json")["rows"] for role in study.ROLES}
    base = fresh[BASE]["4"]
    families = sorted({r["family"] for r in base})
    by_fresh,cluster = {},{}
    for role,shapes in fresh.items():
        for block in shapes.values():
            matched(block,base)
        both = [a["strict"] and b["strict"] for a,b in zip(shapes["4"],shapes["1"],strict=True)]
        cluster[role] = np.array([[p for r,p in zip(base,both,strict=True) if r["family"]==family]
                                  for family in families]).mean(1)
        by_fresh[role] = {"both":{m:sum(p and r["mode"]==m for r,p in zip(base,both,strict=True))
                                  for m in ("index","visit")},
                          "shape":{key:study.guard.sorting.counts(block) for key,block in shapes.items()}}
    rng = np.random.default_rng(202612221104)
    draw = rng.integers(len(families),size=(20000,len(families)))
    fresh_pairs = {name:paired(cluster[NEW],cluster[name],draw) for name in (BASE,PRIOR)}
    teachers = [cluster[r] for r in ("code31","math31")]
    teacher_draw = np.maximum(teachers[0][draw].mean(1),teachers[1][draw].mean(1))
    teacher_delta = cluster[NEW][draw].mean(1)-teacher_draw
    fresh_pairs["strongest_teacher"] = {"delta_pp":float(100*(cluster[NEW].mean()-max(x.mean() for x in teachers))),
                                       "ci95_pp":(100*np.quantile(teacher_delta,[.025,.975])).tolist()}

    canaries = {role:load(REPORT/f"{role}_canary.json")["rows"] for role in (BASE,PRIOR,NEW)}
    neutral = {}
    for role,block in canaries.items():
        matched(block,canaries[BASE])
        neutral[role] = {"exact":sum(same(a,b) for a,b in zip(block,canaries[BASE],strict=True)),
                         "correct":sum(q["correct"] for q in block),"strict":sum(q["strict"] for q in block)}

    archived = {role:load(study.study.REPORT/f"{role}_humaneval_guard.json")["rows"] for role in (BASE,PRIOR)}
    edited = set(load(study.candidate.PROOF)["editable"])
    current = load(REPORT/f"{NEW}_human.json")["rows"]
    matched(current,archived[BASE])
    endings = set(study.study.freeze()["stops"])
    raw = {role:[r | {"strict":r["correct"] and r["eos"]} for r in rows] for role,rows in archived.items()}
    raw[NEW] = [q | {"tokens":q["tokens"][:-1] if q["tokens"][-1] in endings else q["tokens"]}
                for q in current]
    human = {}
    baseline = raw[BASE]
    draw = rng.integers(len(baseline),size=(20000,len(baseline)))
    for role,rows in raw.items():
        matched(rows,baseline)
        diff = [next(((i,a,b) for i,(a,b) in enumerate(zip(x["tokens"],y["tokens"])) if a!=b),None)
                for x,y in zip(baseline,rows,strict=True)]
        human[role] = {"correct":sum(r["correct"] for r in rows),"strict":sum(r["strict"] for r in rows),
                       "gains":[y["id"] for x,y in zip(baseline,rows,strict=True) if y["correct"] and not x["correct"]],
                       "losses":[y["id"] for x,y in zip(baseline,rows,strict=True) if x["correct"] and not y["correct"]],
                       "different_first_tokens":sum(d is not None for d in diff),
                       "first_differences_in_balanced_rows":sum(d is not None and bool(edited&set(d[1:])) for d in diff),
                       "paired_to_original":paired([q["correct"] for q in rows],[q["correct"] for q in baseline],draw)}
    output = {"pins":{str(p):sha(p) for p in files},"fresh":by_fresh,"fresh_paired":fresh_pairs,
              "mbpp":neutral,"human":human}
    write_json(REPORT/"independent_summary.json",output)
    print({k:v for k,v in output.items() if k!="pins"},flush=True)


if __name__=="__main__":
    report()
