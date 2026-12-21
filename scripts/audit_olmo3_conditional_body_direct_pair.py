"""Measure literal oracle action and equal-dose foil separately from fitted transport."""

from pathlib import Path

import torch

from scripts import audit_olmo3_conditional_body_transport as experiment
from scripts.ifeval_run import sha, verify, write_json


prior, study = experiment.prior, experiment.study
forks, archive = experiment.target.forks, experiment.target
LOCK,OUT = (experiment.REPORT/f"{name}.json" for name in ("direct_pair_protocol","direct_pair_native"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    plan = experiment.freeze()
    source = prior.pinned(archive.LOCK)
    profiles = {key:item for key,item in source["proposals"].items() if item["stratum"]=="operation_repair"}
    if len(profiles)!=2:
        raise ValueError("Need two independently registered operation controls")
    files = (Path(__file__),Path(forks.__file__),experiment.LOCK,archive.LOCK,experiment.measured.OUT)
    record = {"pins":{str(p):sha(p) for p in files},"gpu":4,"profiles":profiles,
              "scope":"Explicit target-informed upper bound and same-dose foil. Replay the exact native operation "
                      "prefix, force one already validated correct action only if full native rank and distance "
                      "match the existing limits, then allow completely free native continuation. The output is "
                      "independent of source transport fitting and cannot select a transfer arm."}
    write_json(LOCK,record)
    return record


@torch.inference_mode()
def run():
    setup = freeze()
    plan = prior.pinned(archive.LOCK)
    results = {}
    with prior.gpu_lease(setup["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok = prior.model(plan,study.STUDENT,device)
        for key, item in setup["profiles"].items():
            rows = {}
            for shape,event in item["shapes"].items():
                records={r["id"]:r for r in plan["native_source_rows"][shape]}
                spec={"id":key,"batch":event["batch"],"lane":event["lane"]}
                result=forks.interventions(net,tok,plan|{"cap":experiment.freeze()["cap"]},spec,event,int(shape),records)
                rows[shape]=result
                print("direct pair native",key,shape,{k:v for k,v in result.items() if k not in ("wrap","foil")},
                      {k:(bool(v["forced_steps"]),v["strict"],len(v["tokens"])) for k,v in result.items()
                       if k in ("wrap","foil")},flush=True)
            results[key]=rows
    experiment.WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    raw=experiment.WORK/"direct_pair.raw.json"
    experiment.source.scoring.source.fixed.reserved.write_private(raw,results)
    details={key:{shape:{k:{"applied":bool(v["forced_steps"]),"strict":v["strict"],"tokens":len(v["tokens"])}
                        if k in ("wrap","foil") else v for k,v in event.items()} for shape,event in rows.items()}
             for key,rows in results.items()}
    write_json(OUT,{"pins":{str(LOCK):sha(LOCK)},"raw":str(raw),"raw_sha256":sha(raw),"results":details})
    proof=prior.pinned(OUT)
    verify(Path(proof["raw"]),proof["raw_sha256"])


if __name__=="__main__":
    run()
