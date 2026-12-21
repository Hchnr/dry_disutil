"""Compile one physically bounded rank-one teacher boundary contrast."""

from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo3_boundary_teacher_contrast as signal
from scripts import eval_olmo3_boundary_contrast as experiment
from scripts import audit_olmo3_conditional_body_transport as geometry
from scripts.ifeval_run import sha, verify, write_json


driver,prior,graft=experiment.driver,experiment.prior,experiment.graft
REPORT,WORK=experiment.REPORT,experiment.WORK
LOCK,FIT,RELOAD,OUT=(REPORT/f"{name}.json" for name in (
    "physical_protocol","physical_source_fit","physical_reload","prospective_paired"))
ROLE="boundary_teacher_contrast_rank1"
MODEL=REPORT/f"{ROLE}.json"
DOSES=(.005,.01,.02)
PRIMARY="code31"


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    experiment.freeze()
    rows=experiment.rows(signal.OUT)["rows"]
    recorded=prior.pinned(signal.LOCK)["source"]
    qualified=[]
    for item in rows:
        value=item["contrasts"][PRIMARY]["teacher_semantic_difference"]
        if value>=.25:
            candidate=next(q for q in recorded if q["case"]==item["case"] and q["shape"]==item["shape"]
                           and q["position"]==item["position"])
            qualified.append(candidate|{"teacher_difference":value})
    common={r["pair"] for r in qualified if {q["shape"] for q in qualified if q["pair"]==r["pair"]}=={1,4}}
    qualified=[r for r in qualified if r["pair"] in common]
    ids=sorted({tuple(row["targets"][key] for key in ("inclusive","strict")) for row in qualified})
    paths=(Path(__file__),Path(signal.__file__),Path(experiment.__file__),experiment.LOCK,experiment.BASE,signal.LOCK,signal.OUT)
    plan={"pins":{str(path):sha(path) for path in paths},"ratified_source":qualified,"independent_train_families":sorted(common),
          "row_pairs":ids,"teacher":PRIMARY,"training_gpu":4,"prospective_gpu":3,"relative_tiers":list(DOSES),
          "minimum_margin_gain":.125,"minimum_distinct_families":2,"ridge_fraction":.01,
          "scope":"Train on Code3.1 semantic contrasts only, controlling shared true generated program prefixes. "
                  "Use one rank-one common-token-pair head edit, with at most two BF16 vocabulary rows and at most "
                  "2 percent relative norm. Select the first tier improving median assigned-action margin in both "
                  "shapes without losing a previous winner on controlled prefixes. Because the native training "
                  "execution is at ceiling, require completely free B1/B4 training preservation. Hold new "
                  "programs closed until independent physical source replay is successful."}
    write_json(LOCK,plan)
    return plan


def install(net,ids,rows):
    net.lm_head.weight.index_copy_(0,ids,rows.to(ids.device))


def source_words(roll):
    return driver.words(roll)


@torch.inference_mode()
def fit(config,device):
    if FIT.exists():
        return prior.pinned(FIT)
    plan=experiment.freeze()
    result={"pins":{str(LOCK):sha(LOCK)},"published":False,"tiers":[]}
    if len(config["independent_train_families"])<config["minimum_distinct_families"] or len(config["row_pairs"])!=1:
        write_json(FIT,result|{"failure":"Insufficient shared and shape-complete teacher boundary contrasts"})
        return result
    inc,exc=config["row_pairs"][0]
    edited=sorted([inc,exc])
    ids=torch.tensor(edited,device=device)
    net,tok=prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
    original=net.lm_head.weight.index_select(0,ids).clone()
    activations,labels,points=[],[],[]
    for pair in config["ratified_source"]:
        states={}
        for mode,which in (("inclusive",inc),("strict",exc)):
            profile=pair["profiles"][mode]
            trace=geometry.capture(net,tok,plan,profile)
            state=trace.hidden[profile["lane"],-1].float()
            states[mode]=state
            activations.append(state)
            labels.append(pair["teacher_difference"]*(1. if mode=="inclusive" else -1.))
            points.append((pair["shape"],profile["lane"],trace,which))
        activations.append(.5*(states["inclusive"]+states["strict"]))
        labels.append(0.)
    H=torch.stack(activations).double()
    Gram=H@H.T
    regularizer=config["ridge_fraction"]*Gram.diag().mean()
    projection=H.T@torch.linalg.solve(Gram+regularizer*torch.eye(len(H),device=device,dtype=torch.float64),
                                     torch.tensor(labels,device=device,dtype=torch.float64))
    projection=projection.float()/projection.norm()
    directions=torch.stack([projection if i==inc else -projection for i in edited])
    radius=float(original.float().norm(dim=1).min())
    for tier in config["relative_tiers"]:
        attempt=(original.float()+tier*radius*directions).bfloat16()
        install(net,ids,attempt)
        outcomes=[]
        protected=True
        for shape,lane,trace,wanted in points:
            original_scores=geometry.top(trace.head,wanted)
            actual=net.lm_head(trace.hidden)[lane,-1].float()
            after=geometry.top(actual,wanted)
            protected=protected and (original_scores["rank"]!=1 or after["rank"]==1)
            outcomes.append({"shape":shape,"before":original_scores,"after":after,
                             "difference":after["margin_over_other"]-original_scores["margin_over_other"]})
        gain={shape:float(torch.tensor([r["difference"] for r in outcomes if r["shape"]==shape]).median())
              for shape in (4,1)}
        detail={"relative":tier,"gain":gain,"retained":protected,"probes":outcomes,
                "actual_relative":(attempt.float()-original.float()).norm(dim=1).div(original.float().norm(dim=1)).tolist()}
        result["tiers"].append(detail)
        print("source bounded rank-one contrast",tier,gain,protected,flush=True)
        if (not protected or min(gain.values())<config["minimum_margin_gain"] or
                max(detail["actual_relative"])>.02005):
            continue
        cases=prior.READ(experiment.CAL)
        native={str(shape):prior.OLD.generate(net,tok,cases,plan|{"batch":shape}) for shape in (4,1)}
        detail["native_strict"]={shape:sum(r["strict"] for r in records) for shape,records in native.items()}
        detail["all_training_strict"]=all(r["strict"] for group in native.values() for r in group)
        if not detail["all_training_strict"]:
            continue
        experiment.save(REPORT/"source_native_candidate.json",native,(experiment.LOCK,LOCK))
        payload={"models":{prior.CHILD:plan["model"]},"edited":edited}
        with patch.multiple(prior,REPORT=REPORT,WORK=WORK,LOCK=LOCK):
            audit=prior.publish(payload,ROLE,attempt.cpu(),{"boundary_contrast":True,"calibration_pairs":len(
                config["independent_train_families"])})
        result.update(published=True,rows=edited,audit=audit,training_probe_l2_target=tier,
                      source_native_candidate_sha256=sha(REPORT/"source_native_candidate.json"))
        result["pins"][str(MODEL)]=sha(MODEL)
        break
    if not result["published"]:
        result["failure"]="No frozen dose met whole-source safety and signed full-vocabulary margin improvement"
    write_json(FIT,result)
    return result


def verify_gate(config):
    result=prior.pinned(FIT)
    if not result["published"]:
        return False
    verify(MODEL,result["pins"][str(MODEL)])
    if RELOAD.exists():
        return prior.pinned(RELOAD)["gate"]
    with prior.gpu_lease(config["prospective_gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        plan=experiment.freeze()
        candidate=prior.READ(MODEL)
        model,tok=prior.model({"models":{ROLE:candidate}},ROLE,device)
        cases=prior.READ(experiment.CAL)
        original=experiment.rows(experiment.BASE)
        registered=experiment.rows(REPORT/"source_native_candidate.json")
        evidence={}
        for shape in (4,1):
            records=prior.OLD.generate(model,tok,cases,plan|{"batch":shape})
            evidence[str(shape)]={"strict":sum(r["strict"] for r in records),
                                  "exact_published":sum(source_words(r)==source_words(w) for r,w in zip(
                                      records,registered[str(shape)],strict=True)),
                                  "old_strict_retained":sum(b["strict"] and r["strict"] for b,r in zip(
                                      original[str(shape)],records,strict=True))}
        lexical_retained=0
        for pair in config["ratified_source"]:
            for mode,profile in pair["profiles"].items():
                state=geometry.capture(model,tok,plan,profile)
                lexical_retained+=int(state.head.argmax())==pair["targets"][mode]
        gate=all(v["strict"]==len(cases) for v in evidence.values()) and lexical_retained==2*len(config["ratified_source"])
    write_json(RELOAD,{"pins":{str(path):sha(path) for path in (LOCK,FIT,MODEL,experiment.BASE,
                                                              REPORT/"source_native_candidate.json")},
                       "gate":gate,"source":evidence,"exact_operator_winners":lexical_retained,
                       "registered_operator_winners":2*len(config["ratified_source"])})
    return gate


def main():
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","verify"))
    args=cli.parse_args()
    config=freeze()
    if args.stage=="fit":
        with prior.gpu_lease(config["training_gpu"]) as device:
            torch.set_float32_matmul_precision("highest")
            result=fit(config,device)
        print(result["published"],result.get("failure"),flush=True)
    else:
        print(verify_gate(config),flush=True)


if __name__=="__main__":
    main()
