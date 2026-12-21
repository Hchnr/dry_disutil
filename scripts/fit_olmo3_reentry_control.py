"""Physically write a verified local loop action while protecting neutral native paths."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo3_reentry_control_forks as discovery
from scripts import audit_olmo3_reentry_early_teacher as early
from scripts import audit_olmo3_reentry_equivalent_actions as equivalent
from scripts import audit_olmo3_reentry_shared_semantic_body as body
from scripts import eval_olmo3_reentry_control as study
from scripts import olmo3_native_margin_fit as oracle
from scripts.ifeval_run import sha, verify, write_json


prior,driver,graft=study.prior,study.driver,study.graft
REPORT,WORK=study.REPORT,study.WORK
LOCK,FIT,RELOADED=(REPORT/f"{f}.json" for f in ("physical_protocol","physical_fit","independent_reload"))
ROLE="reentry_native_control_flow"
MODEL=REPORT/f"{ROLE}.json"


def evidence(row):
    native=list(row["states"].values())
    if len(native)!=2 or not all(v.get("release",{}).get("strict") and len(v["release"]["actions"])==1
                                 for v in native):
        return False
    foil=all(v.get("foil",{}).get("actions") and not v["foil"]["strict"] for v in native)
    teacher=any(all(r["own_margin"]>0 and r["inverse_margin"]<0 for r in group.values())
                for group in row["teachers"].values())
    return foil or teacher


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    result=study.saved(discovery.RESULT)
    alternatives=[*study.saved(equivalent.RESULT)["rows"],*study.saved(early.RESULT)["rows"]]
    resident=study.saved(body.RESULT)["cases"]
    shapes=study.saved(study.BASE)
    cases=prior.READ(study.CAL)
    accepted={key:value for key,value in result["cases"].items() if evidence(value)}
    proof={key:"native_close_token" for key in accepted}
    for row in alternatives:
        if row["id"] not in accepted and evidence(row):
            accepted[row["id"]]=row
            proof[row["id"]]="native_close_token_control"
    for key,row in resident.items():
        if key not in accepted and evidence(row):
            accepted[key]=row
            proof[key]="same_dose_bounded_FFN_control"
    ids=sorted({b for r in accepted.values() for v in r["states"].values()
                for step in v["release"]["actions"] for b in (step["target"],step["native"])})
    cohorts=[]
    for shape in (4,1):
        key=str(shape)
        for start in range(0,len(cases),shape):
            limit=start+shape
            records=[]
            for item,old in zip(cases[start:limit],shapes[key][start:limit],strict=True):
                p=item["id"]
                if p!=old["id"]:
                    raise ValueError("Native training queue differs from its fixed roster")
                role="repair" if p in accepted else "preserve" if old["strict"] else "filler"
                tokens=accepted[p]["states"][key]["release"]["tokens"] if p in accepted else driver.words(old)
                records.append({"id":p,"kind":role,"input_ids":item["input_ids"],"target":tokens})
            cap=max((len(state["target"]) for state in records if state["kind"]!="filler"),default=0)
            if cap:
                for state in records:
                    if state["kind"]=="filler":
                        state["target"]=state["target"][:cap]
                cohorts.append({"cohort":f"reentry_train_b{shape}","shape":shape,"rows":records})
    dependencies=(Path(__file__),Path(discovery.__file__),Path(oracle.__file__),study.LOCK,study.BASE,
                  discovery.LOCK,discovery.RESULT,equivalent.LOCK,equivalent.RESULT,early.LOCK,early.RESULT,
                  body.LOCK,body.RESULT)
    plan={"pins":{str(path):sha(path) for path in dependencies},"editable":ids,"new_cases":sorted(accepted),
          "source_proofs":proof,"calibration":cohorts,"row_radius_tiers":[.005,.015,.03,.05],"max_active_rounds":8,
          "max_positions_per_round":32,"max_adjacent_moves_per_row":160,"rounding_buffer":.0005,
          "alpha_limit":.05,"dual_iterations":2400,"train_gpu":4,"verify_gpu":3,
          "scope":"Only the published actual local-action or bounded-body source paths may enter a physical fit. A repair "
                  "must be strictly correct in both native shapes and have either a failed matched one-action "
                  "foil in both or a measured teacher relative preference flip on opposite specifications. The "
                  "bounded-body arm must have failed both norm-matched controls at the identical natural prefix. "
                  "Keep all originally correct training and neutral/halt paths at their actual native logits. "
                  "Fit at most four existing vocabulary rows, same parameter count. Re-run independently from "
                  "written native weights and require zero regressions plus real repaired behavior before any "
                  "prospective cohort is scored."}
    write_json(LOCK,plan)
    return plan


@torch.inference_mode()
def fit(plan):
    if FIT.exists():
        return prior.pinned(FIT)
    config=study.freeze()
    report={"pins":{str(LOCK):sha(LOCK)},"published":False,"source_repaired":plan["new_cases"]}
    if not plan["new_cases"] or not 0<len(plan["editable"])<=4:
        write_json(FIT,report|{"failure":"No verified native dual-geometry semantic action pair within recorded row scope"})
        return prior.pinned(FIT)
    with prior.gpu_lease(plan["train_gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        unmodified,tok=prior.model({"models":{graft.ROLE:config["model"]}},graft.ROLE,device)
        ids=torch.tensor(plan["editable"],device=device)
        original=unmodified.lm_head.weight.index_select(0,ids).clone()
        steps,frames,conflicts,costs=oracle.capture(unmodified,config|{"calibration":plan["calibration"]},ids,
                                                   allow_conflicts=True)
        report.update({"capture":costs,"conflicts":conflicts,"trained_positions":len(frames)})
        if conflicts:
            write_json(FIT,report|{"failure":"Source replay exposed an unrelated immutable competitor"})
            return prior.pinned(FIT)
        aa=oracle.cache_agreement(steps,unmodified.lm_head)
        if aa["mismatching_logits"]:
            raise ValueError("The exact cached source readout does not match the full native head")
        initial,_=oracle.measure(steps)
        for step in steps:
            step.loaded_logits=None
        constraints=oracle.Constraints(frames,ids)
        anchor=original.double().cpu().numpy()
        proposal,trace=graft.optimize(plan,constraints,initial,unmodified,steps,ids,anchor,anchor,.0501)
        report.update(trace=trace,cache_parity=aa)
        if proposal is None:
            write_json(FIT,report|{"failure":"The bounded same-parameter update did not meet the exact native guard constraints"})
            return prior.pinned(FIT)
        with patch.multiple(prior,REPORT=REPORT,WORK=WORK,LOCK=LOCK):
            stats=prior.publish({"models":{prior.CHILD:config["model"]},"edited":plan["editable"]},ROLE,proposal,
                                {"paired_control_flow":True,"native_training_repair_programs":len(plan["new_cases"])})
        report.update(published=True,audit=stats)
        report["pins"][str(MODEL)]=sha(MODEL)
    write_json(FIT,report)
    return prior.pinned(FIT)


@torch.inference_mode()
def verify_free(plan):
    if RELOADED.exists():
        return prior.pinned(RELOADED)
    result=prior.pinned(FIT)
    if not result["published"]:
        return {"qualified":False}
    verify(MODEL,result["pins"][str(MODEL)])
    cases=prior.READ(study.CAL)
    baseline=study.saved(study.BASE)
    desired=set(plan["new_cases"])
    config=study.freeze()
    with prior.gpu_lease(plan["verify_gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok=prior.model({"models":{ROLE:prior.READ(MODEL)}},ROLE,device)
        content,evidence={},{}
        for shape in (4,1):
            generated=prior.OLD.generate(net,tok,cases,config|{"batch":shape})
            content[str(shape)]=generated
            loss=[b["id"] for b,c in zip(baseline[str(shape)],generated,strict=True) if b["strict"] and not c["strict"]]
            restored=[c["id"] for c in generated if c["id"] in desired and c["strict"]]
            evidence[str(shape)]={"losses":loss,"restored":restored,"strict":sum(c["strict"] for c in generated),
                                  "strata":dict(Counter(q["mode"] for q,c in zip(cases,generated,strict=True) if c["strict"]))}
    qualified=all(not r["losses"] and set(r["restored"])==desired for r in evidence.values())
    study.store(REPORT/"independent_reload_raw.json",content,(LOCK,FIT,MODEL))
    out={"pins":{str(p):sha(p) for p in (LOCK,FIT,MODEL,REPORT/"independent_reload_raw.json")},
         "qualified":qualified,"native":evidence}
    write_json(RELOADED,out)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","verify"))
    args=parser.parse_args()
    plan=freeze()
    print(fit(plan) if args.stage=="fit" else verify_free(plan),flush=True)
