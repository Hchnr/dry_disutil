"""Check whether exact two-source residual interpolation transfers a native operation."""

from pathlib import Path

import torch

from scripts import audit_olmo3_conditional_body_transport as experiment
from scripts import run_olmo3_conditional_body_transport_native_siblings as replay
from scripts.ifeval_run import sha, write_json


prior,source,support = experiment.prior,experiment.source,experiment.support
LOCK,OUT = (experiment.REPORT/f"{name}.json" for name in (
    "exact_rank2_control_protocol","exact_rank2_control_outcome"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    original = replay.freeze()
    pins = (Path(__file__),Path(experiment.__file__),Path(replay.__file__),replay.LOCK,experiment.LOCK)
    control = original | {"pins":{str(path):sha(path) for path in pins},"gpu":4,
                          "scope":"Train the same rank-two student-feature-to-FFN map on the exact same two sources. "
                                  "In a fixed calibration comparison rerun the originally regularized .15 case and an "
                                  "unregularized interpolation. Check both source actions, then run the unregularized "
                                  "map on the previously registered different operations and literal states. No target "
                                  "labels enter calibration or proposed update, no residue holdout access."}
    write_json(LOCK,control)
    return control


@torch.inference_mode()
def run():
    plan = freeze()
    if OUT.exists():
        return prior.pinned(OUT)
    support_rows = {key:{r["shape"]:r for r in values} for key,values in plan["training"].items()}
    tests = {}
    for row in plan["independent_operations"]:
        tests.setdefault(row["id"],{})[row["shape"]]=row
    outputs = {}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        role = source.graft.ROLE
        student,tok = prior.model({"models":{role:plan["student"]}},role,device)
        features,directions,native = [],[],{}
        for key,profiles in support_rows.items():
            states={shape:experiment.capture(student,tok,plan,profile) for shape,profile in profiles.items()}
            delta,solver=support.shared_fit(student,tok,plan,profiles,states,profiles[1]["target"])
            if delta is None:
                raise ValueError("The independent receiver cannot reproduce a frozen training constraint")
            features.append(torch.stack([experiment.feature(state) for state in states.values()]).mean(0))
            directions.append(delta)
            native[key]={"norm":float(delta.norm()),"fit":solver}
        X,Y=torch.stack(features),torch.stack(directions)
        gram=X@X.T
        ceiling=float(Y.norm(dim=1).max())
        calibration={}
        I=torch.eye(len(gram),device=device)
        for i,(key,profiles) in enumerate(support_rows.items()):
            rows={}
            for name,alpha in (("ridge",plan["feature_ridge"]),("exact",0.0)):
                inverse=gram+alpha*float(gram.diag().mean())*I
                vector=experiment.cap_patch(torch.linalg.solve(inverse,gram[:,i])@Y,ceiling)
                report={}
                for shape,profile in profiles.items():
                    actual,_=support.native_state(student,tok,plan,profile,vector)
                    report[shape]=experiment.top(actual.head,profile["target"])|{"norm":actual.realized[31]}
                rows[name]=report
            calibration[key]=rows
            print("fit source native rank",key,{name:{shape:(r["rank"],r["margin_over_other"]) for shape,r in result.items()}
                                                for name,result in rows.items()},flush=True)
        for key,profiles in tests.items():
            states={shape:experiment.capture(student,tok,plan,profile) for shape,profile in profiles.items()}
            context=torch.stack([experiment.feature(s) for s in states.values()]).mean(0)
            coefficients=torch.linalg.solve(gram,X@context)
            vector=experiment.cap_patch(coefficients@Y,ceiling)
            checks={}
            for shape,profile in profiles.items():
                baseline=int(states[shape].head.argmax())
                diagnosed,_=support.native_state(student,tok,plan,profile,vector)
                action=profile["expected_action"]
                check=experiment.top(diagnosed.head,action)|{"native":baseline,"actual_norm":diagnosed.realized[31]}
                if "span_difference_indices-wrapped" in key or baseline!=check["argmax"]:
                    _,final=support.native_state(student,tok,plan,profile,vector,full=True)
                    tokens=source.words(final)
                    matches=tokens[:profile["step"]]==profile["prefixes"][profile["lane"]]
                    check["free"]={"matched":matches,"strict":matches and final["strict"],"tokens":len(tokens),
                                   "eos":final["terminal"],"score":final["score"]}
                checks[shape]=check
            outputs[key]={"coefficients":coefficients.cpu().tolist(),"shapes":checks}
            print("exact trained map on separate operation",key,{s:(r["argmax"],r["rank"],r["margin_over_other"],
                                                                  r.get("free")) for s,r in checks.items()},flush=True)
            write_json(OUT,{"pins":{str(LOCK):sha(LOCK)},"training_calibration":calibration,"native_source":native,
                            "independent_operations":outputs})
    return prior.pinned(OUT)


if __name__=="__main__":
    run()
