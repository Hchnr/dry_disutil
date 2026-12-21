"""Execute the fixed Code3.1 comparison cap in parallel without changing B6 groups."""

import argparse
from pathlib import Path

from scripts import audit_olmo31_fixed_fusion_train_math as study
from scripts.ifeval_run import sha, verify, write_json


ORIGINAL_REPORT,ORIGINAL_WORK,ORIGINAL_LOCK=study.REPORT,study.WORK,study.LOCK
REPORT=ORIGINAL_REPORT/"code_reference_shards"
WORK=ORIGINAL_WORK/"code_reference_shards"
LOCK=REPORT/"protocol.json"


def freeze():
    base=study.freeze()
    if LOCK.exists():
        result=study.prior.READ(LOCK)
        for p,d in result["pins"].items():
            verify(Path(p),d)
        return base,result
    PLAN={str(i):list(range((i-1)*12,i*12)) for i in (1,2)}
    if len(base["cases"])!=24 or base["batch"]!=6:
        raise ValueError("The shard adapter requires the fixed four original B6 batches")
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    result={"pins":{str(p):sha(p) for p in (ORIGINAL_LOCK,Path(__file__),Path(study.__file__))},
            "positions_by_gpu":PLAN,"scope":"Same fixed Code3.1 teacher on the same originally ordered B6 batches; "
            "split whole batches between two GPUs for runtime only. Prompt IDs, generation and scoring are unchanged."}
    write_json(LOCK,result)
    print("native Code3.1 shard schedule locked",sha(LOCK),flush=True)
    return base,result


def run(plan,lock,gpu):
    study.REPORT,study.WORK,study.LOCK=REPORT/f"gpu{gpu}",WORK/f"gpu{gpu}",LOCK
    study.REPORT.mkdir(parents=True,exist_ok=True)
    study.WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    piece=[plan["cases"][i] for i in lock["positions_by_gpu"][str(gpu)]]
    study.run(plan|{"cases":piece},"code31",gpu)


def combine(plan,lock):
    combined=ORIGINAL_REPORT/"code31.json"
    if combined.exists():
        verify(ORIGINAL_LOCK,study.prior.READ(combined)["protocol_sha256"])
        return
    rows,pins=[],{str(LOCK):sha(LOCK)}
    for gpu,positions in lock["positions_by_gpu"].items():
        file=REPORT/f"gpu{gpu}"/"code31.json"
        receipt=study.prior.READ(file)
        verify(LOCK,receipt["protocol_sha256"])
        source=WORK/f"gpu{gpu}"/"code31_raw.json"
        verify(source,receipt["raw_sha256"])
        raw=study.prior.READ(source)
        verify(LOCK,raw["protocol_sha256"])
        if raw["gpu"]!=int(gpu) or raw["role"]!="code31" or [r["id"] for r in raw["rows"]]!=[
                plan["cases"][i]["id"] for i in positions]:
            raise ValueError("The Code3.1 shard did not use its exact registered inputs")
        rows.extend(raw["rows"])
        pins[str(file)]=sha(file)
    answer=ORIGINAL_WORK/"code31_raw.json"
    write_json(answer,{"protocol_sha256":sha(ORIGINAL_LOCK),"role":"code31","gpu":[1,2],"rows":rows})
    write_json(combined,{"protocol_sha256":sha(ORIGINAL_LOCK),"raw_sha256":sha(answer),"role":"code31",
                         "gpus":[1,2],"shard_pins":pins,
                         "rows":[{"id":r["id"],**study.prior.brief(r)} for r in rows]})
    print("Code3.1 comparison sealed",sha(combined),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("freeze","run","combine"))
    ap.add_argument("--gpu",choices=(1,2),type=int,default=1)
    args=ap.parse_args()
    plan,lock=freeze()
    if args.stage=="run":
        run(plan,lock,args.gpu)
    elif args.stage=="combine":
        combine(plan,lock)
