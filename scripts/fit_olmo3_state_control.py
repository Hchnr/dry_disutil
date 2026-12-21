"""Publish and independently verify one model with multiple certified state-control sites."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo3_state_control_examples as examples
from scripts import audit_olmo3_state_control_forks as native
from scripts import eval_olmo3_state_control_validation as independent
from scripts import olmo3_native_margin_fit as oracle
from scripts.ifeval_run import sha, verify, write_json


study,prior=native.study,native.prior
graft=study.previous.graft
LOCK,FIT,FREE=[study.receipt(n) for n in ("physical_protocol","physical_fit","physical_free")]
ROLE="state_control_compact_multi_fork"
MODEL=study.receipt(ROLE)
MAX_ROWS=8


def source_collections():
    old=study.saved(study.previous.REPORT/"independent_reload_raw.json")
    past=study.parent.study.saved(study.previous.REPORT/"prospective_causal.json")
    return [
        ("new_source",prior.READ(study.CAL),study.saved(study.receipt("student")),study.CAP),
        ("old_training",prior.READ(study.previous.CAL),old,384),
        ("old_prospective",prior.READ(study.previous.HOLD),past["primary"],384),
        ("old_author",prior.READ(study.parent.SUPPLEMENT),past["independent_author"],384),
    ]


def fork(row):
    return tuple((a["native"],a["target"]) for a in row["states"]["4"]["release"]["actions"])


def choose():
    ordered=[]
    for source, receipt in (("no_example",native.OUT),("one_teacher_example",examples.OUT)):
        if len({fork(row)[0] for _,row in ordered})>=2:
            break
        if not receipt.exists():
            raise FileNotFoundError(str(receipt))
        outcome=study.saved(receipt)
        ordered.extend((source,r) for r in outcome["qualified"].values() if native.accepted(r["states"]))
    ordered.sort(key=lambda entry:(len(fork(entry[1])),entry[0]!="no_example", entry[1]["id"],entry[1]["anchor"]))
    used=set()
    accepted={}
    for mode,row in ordered:
        if row["id"] in accepted:
            continue
        needed={word for action in fork(row) for word in action}
        if len(used|needed)>MAX_ROWS:
            continue
        used.update(needed)
        accepted[row["id"]]=row|{"source":mode}
    return sorted(used),accepted


def format_calibration(accepted):
    groups=[]
    for name,cases,record,_ in source_collections():
        for shape in (4,1):
            key=str(shape)
            for j in range(0,len(cases),shape):
                batch=[]
                for case,natural in zip(cases[j:j+shape],record[key][j:j+shape],strict=True):
                    k=case["id"]
                    if k!=natural["id"]:
                        raise ValueError("The previously scored source group geometry changed")
                    new=accepted.get(k) if name=="new_source" else None
                    role="repair" if new else "preserve" if natural["strict"] else "filler"
                    target=(new["states"][key]["release"]["tokens"] if new else study.driver.words(natural))
                    batch.append({"id":k,"input_ids":case["input_ids"],"target":target,"kind":role})
                budget=max((len(r["target"]) for r in batch if r["kind"]!="filler"),default=0)
                if budget:
                    for r in batch:
                        if r["kind"]=="filler":
                            r["target"]=r["target"][:budget]
                    groups.append({"cohort":f"{name}_b{shape}","shape":shape,"rows":batch})
    return groups


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    independent.freeze()
    edit,accepted=choose()
    proofs={k:{"source":r["source"],"teacher":r["teacher"],"anchor":r["anchor"],"family":r["family"],
               "actions":fork(r)} for k,r in accepted.items()}
    sites={fork(r)[0] for r in accepted.values()}
    deps=(Path(__file__),Path(oracle.__file__),Path(graft.__file__),study.LOCK,study.receipt("student"),
          native.OUT,independent.LOCK,study.parent.OUT,study.parent.physical.RELOADED,
          study.previous.REPORT/"independent_reload_raw.json",study.previous.REPORT/"prospective_causal.json")
    if any(row["source"]=="one_teacher_example" for row in accepted.values()):
        deps=(*deps,examples.OUT)
    result={"pins":{str(f):sha(f) for f in deps},"editable":edit,"anchors":proofs,"distinct_initial_actions":len(sites),
            "calibration":format_calibration(accepted) if len(sites)>=2 else [],"row_radius_tiers":[.01,.025,.05],
            "max_active_rounds":10,"max_positions_per_round":32,"max_adjacent_moves_per_row":160,
            "rounding_buffer":.0005,"alpha_limit":.05,"dual_iterations":2400,"fit_gpu":3,"free_gpu":4,
            "scope":"Write existing output rows only. Include distinct initial teacher action pairs across at least two "
                    "new train programs and retain all actual previously successful trajectories of the immediate model. "
                    "External and independently authored outputs never guide source or fitting. Verification must re-create "
                    "all planned new successes with strict execution and native EOS and retain each prior strict full path."}
    write_json(LOCK,result)
    return result


@torch.inference_mode()
def fit(plan):
    if FIT.exists():
        return prior.pinned(FIT)
    pins={str(LOCK):sha(LOCK)}
    result={"pins":pins,"published":False,"distinct_initial_actions":plan["distinct_initial_actions"]}
    if plan["distinct_initial_actions"]<2:
        write_json(FIT,result|{"failure":"No two verified distinct initial intervention sites"})
        return prior.pinned(FIT)
    base=study.freeze()
    with prior.gpu_lease(plan["fit_gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,_=prior.model({"models":{"base":base["model"]}},"base",device)
        ids=torch.tensor(plan["editable"],device=device)
        original=net.lm_head.weight.index_select(0,ids).double().cpu().numpy()
        settings=base|{"calibration":plan["calibration"],"cap":384}
        steps,frames,conflicts,costs=oracle.capture(net,settings,ids,allow_conflicts=True)
        result.update(conflicts=conflicts,positions=len(frames),capture=costs)
        if conflicts:
            write_json(FIT,result|{"failure":"Some verified source pivots reveal an immutable rival"})
            return prior.pinned(FIT)
        aa=oracle.cache_agreement(steps,net.lm_head)
        if aa["mismatching_logits"]:
            raise ValueError("Cache and complete native logits disagree")
        measured,_=oracle.measure(steps)
        for s in steps:
            s.loaded_logits=None
        check=oracle.Constraints(frames,ids)
        value,trace=graft.optimize(plan,check,measured,net,steps,ids,original,original,.0501)
        result.update(trace=trace,cache_parity=aa)
        if value is None:
            write_json(FIT,result|{"failure":"No physical write met all preserved native constraints within row bounds"})
            return prior.pinned(FIT)
        with patch.multiple(prior,REPORT=study.REPORT,WORK=study.WORK,LOCK=LOCK):
            audit=prior.publish({"models":{prior.CHILD:base["model"]},"edited":plan["editable"]},ROLE,value,
                 {"distinct_initial_actions":plan["distinct_initial_actions"],"prior_exact_paths_protected":True})
        result.update(published=True,audit=audit)
        pins[str(MODEL)]=sha(MODEL)
    write_json(FIT,result)
    return result


@torch.inference_mode()
def verify_free(plan):
    if FREE.exists():
        return prior.pinned(FREE)
    staged=prior.pinned(FIT)
    if not staged["published"]:
        return {"qualified":False}
    verify(MODEL,staged["pins"][str(MODEL)])
    p=study.freeze()
    counts={}
    data={}
    required=set(plan["anchors"])
    repaired=[]
    with prior.gpu_lease(plan["free_gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok=prior.model({"models":{ROLE:prior.READ(MODEL)}},ROLE,device)
        for name,cases,history,cap in source_collections():
            counts[name],data[name]={},{}
            for shape in (4,1):
                s=str(shape)
                observed=prior.OLD.generate(net,tok,cases,p|{"batch":shape,"cap":cap})
                data[name][s]=observed
                losses=[a["id"] for a,b in zip(history[s],observed,strict=True) if a["strict"] and not b["strict"]]
                changed=[a["id"] for a,b in zip(history[s],observed,strict=True) if a["strict"] and
                         study.driver.words(a)!=study.driver.words(b)]
                gains={b["id"] for a,b in zip(history[s],observed,strict=True) if b["strict"] and not a["strict"]}
                if name=="new_source":
                    repaired.append(gains&required)
                counts[name][s]={"losses":losses,"changes_on_previously_strict":changed,"gains":sorted(gains),
                                 "strict":[sum(r["strict"] for r in history[s]),sum(r["strict"] for r in observed)],
                                 "natural_eos":[sum(r["finish"]=="eos" for r in seq) for seq in (history[s],observed)]}
    observed=set.intersection(*repaired)
    target_ok=observed==required
    guards=not any(m["losses"] or m["changes_on_previously_strict"] for slices in counts.values() for m in slices.values())
    artifact="physical_free_raw"
    study.store(artifact,data,(LOCK,FIT,MODEL))
    summary={"pins":{str(f):sha(f) for f in (LOCK,FIT,MODEL,study.receipt(artifact))},
             "qualified":target_ok and guards,"new_repairs":len(observed),"details":counts}
    write_json(FREE,summary)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","verify"))
    args=parser.parse_args()
    lock=freeze()
    result=fit(lock) if args.stage=="fit" else verify_free(lock)
    print({k:v for k,v in result.items() if k not in {"pins","capture","trace"}},flush=True)
