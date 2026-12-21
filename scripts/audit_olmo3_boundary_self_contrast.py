"""Compare teacher contrast with the pupil's own matched-dose semantic direction."""

from pathlib import Path

import torch

from scripts import fit_olmo3_boundary_teacher_contrast as physical
from scripts.ifeval_run import sha, verify, write_json


prior,signal,experiment=physical.prior,physical.signal,physical.experiment
LOCK,OUT=(experiment.REPORT/f"{name}.json" for name in ("matched_self_protocol","matched_self_audit"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    fitted=prior.pinned(physical.FIT)
    frame=prior.pinned(physical.LOCK)
    if not fitted["published"]:
        raise ValueError("A matched physical control needs one approved teacher contrast")
    verify(physical.MODEL,fitted["pins"][str(physical.MODEL)])
    observed=experiment.rows(signal.OUT)["rows"]
    student={(r["case"],r["shape"],r["position"]):r["contrasts"]["student"]["teacher_semantic_difference"] for r in observed}
    paths=(Path(__file__),physical.LOCK,physical.FIT,physical.MODEL,signal.OUT,experiment.LOCK)
    result={"pins":{str(path):sha(path) for path in paths},"source":[
        r|{"pupil_contrast":student[(r["case"],r["shape"],r["position"])]} for r in frame["ratified_source"]],
        "operator_ids":frame["row_pairs"][0],"ridge_fraction":frame["ridge_fraction"],"gpu":4,
        "scope":"Use matching source contexts, geometry, rows, and physical L2 dose. Construct the alternative "
                "signed direction from the pupil's own inclusive/exclusive semantic contrast. Compare actual "
                "BF16 vocabulary rows and native full-head source margin shifts. Do not access any prospective outcomes."}
    write_json(LOCK,result)
    return result


@torch.inference_mode()
def run():
    control=freeze()
    if OUT.exists():
        return prior.pinned(OUT)
    plan=experiment.freeze()
    inc,exc=control["operator_ids"]
    ordered=sorted((inc,exc))
    with prior.gpu_lease(control["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok=prior.model({"models":{experiment.graft.ROLE:plan["model"]}},experiment.graft.ROLE,device)
        reference=prior.head_rows(prior.READ(physical.MODEL),ordered).to(device)
        ids=torch.tensor(ordered,device=device)
        original=net.lm_head.weight.index_select(0,ids).clone()
        tau,states,probes=[],[],[]
        for pair in control["source"]:
            observed=[]
            for side,key in (("inclusive",inc),("strict",exc)):
                profile=pair["profiles"][side]
                trace=physical.geometry.capture(net,tok,plan,profile)
                lane=profile["lane"]
                chosen=trace.hidden[lane,-1].float()
                tau.append(pair["pupil_contrast"]*(1. if side=="inclusive" else -1.))
                observed.append(chosen)
                states.append(chosen)
                probes.append((pair["shape"],trace,lane,key))
            states.append(.5*(observed[0]+observed[1]))
            tau.append(0.)
        H=torch.stack(states).double()
        gram=H@H.T
        weight=H.T@torch.linalg.solve(gram+control["ridge_fraction"]*gram.diag().mean()*
            torch.eye(len(H),device=device,dtype=torch.float64),torch.tensor(tau,device=device,dtype=torch.float64))
        unit=weight.float()/weight.float().norm()
        direction=torch.stack([unit if key==inc else -unit for key in ordered])
        teacher_delta=reference.float()-original.float()
        pupil=(original.float()+teacher_delta.norm(dim=1)[:,None]*direction).bfloat16()
        self_delta=pupil.float()-original.float()
        measured={}
        for label,new in (("teacher",reference),("pupil",pupil)):
            physical.install(net,ids,new)
            values={}
            for shape,trace,lane,wanted in probes:
                old=physical.geometry.top(trace.head,wanted)
                after=physical.geometry.top(net.lm_head(trace.hidden)[lane,-1].float(),wanted)
                values.setdefault(str(shape),[]).append(after["margin_over_other"]-old["margin_over_other"])
            measured[label]={shape:float(torch.tensor(data).median()) for shape,data in values.items()}
        report={"pins":{str(LOCK):sha(LOCK)},"rows":ordered,"dose_teacher":teacher_delta.norm(dim=1).tolist(),
                "dose_pupil":self_delta.norm(dim=1).tolist(),"cosine":[float(torch.nn.functional.cosine_similarity(
                    a,b,dim=0)) for a,b in zip(teacher_delta,self_delta,strict=True)],
                "bf16_different_coordinates":{k:int((before.view(torch.int16)!=after.view(torch.int16)).sum())
                                              for k,before,after in zip(ordered,reference,pupil,strict=True)},
                "source_margin_gain":measured}
    write_json(OUT,report)
    print(report["cosine"],report["bf16_different_coordinates"],report["source_margin_gain"],flush=True)
    return report


if __name__=="__main__":
    run()
