"""Compare Q/K recovery masks on matched teacher-forced PG-19 and C4 documents."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch

from drydistill.eval_score import batches, score_task, sequences
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_think_panel_students as dense
from scripts import olmo3_qk_readout_budget as audit
from scripts.ifeval_run import sha, verify, write_json


core = audit.transfer
REPORT = audit.REPORT / "prose"
LOCK = REPORT / "protocol.json"
ROLES = ("dense_parent", "transferred_support", *audit.ROLES)
DATA = {"pg19":(Path("data/pg19/wiki_pg19_validation.jsonl"),50),
        "c4":(Path("data/compression_cross_domain/wiki_c4_validation.jsonl"),128)}


def freeze():
    if LOCK.exists():
        plan = core.panel.read(LOCK)
        for path,digest in plan["pins"].items():
            verify(Path(path),digest)
        return plan
    original = audit.freeze()
    roles = {"dense_parent":original["dense"] | {"parameters":original["dense_parameters"]},
             "transferred_support":original["compact"]}
    for role in audit.ROLES:
        roles[role] = core.panel.read(audit.REPORT/f"{role}.json")
        verify(audit.LOCK,roles[role]["protocol_sha256"])
    inputs = (Path(__file__),audit.LOCK,core.LOCK,Path("src/drydistill/eval_score.py"),
              Path("src/drydistill/olmo_rope.py"),*(p for p,_ in DATA.values()),
              *(audit.REPORT/f"{r}.json" for r in audit.ROLES),core.REPORT/"transferred_support.json")
    plan = {"models":roles,"pins":{str(p):sha(p) for p in inputs},"context":2048,"tokens_per_batch":4096,
            "logits_chunk":1024,"draws":20000,"seed":805,"data":{k:[str(p),n] for k,(p,n) in DATA.items()},
            "scope":"Historical PG-19 development and difficult C4, not used in the Q/K mask fit. "
                    "All four frozen artifacts measured. Match exact tokenizer IDs and targets, "
                    "cluster-bootstrap individual same documents, no weight changes or selection."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    return plan


def score(plan, role, device):
    spec = plan["models"][role]
    location = Path(spec["path"])
    if role=="dense_parent":
        model,_ = dense.native.load_model(spec,device)
    else:
        for part,digest in spec["files"].items():
            verify(location/part,digest)
        model = core.load_paired_parent_vocab(location,device)
    if model.dtype!=torch.bfloat16 or sum(x.numel() for x in model.parameters())!=spec["parameters"]:
        raise ValueError("Re-loaded a different physical entity")
    tok = Tokenizer.from_file(str(location/"tokenizer.json"))
    verify(location/"tokenizer.json",sha(Path(plan["models"]["dense_parent"]["path"])/"tokenizer.json"))
    for key,(filename,n) in plan["data"].items():
        source=Path(filename)
        items=list(sequences(source.parent,source.stem,tok,plan["context"]))
        with olmo_layer_rope(model):
            results=score_task(model,list(batches(items,plan["tokens_per_batch"])),plan["logits_chunk"],True)
        if len(results)!=n:
            raise ValueError(f"Different document total in {key}")
        write_json(REPORT/f"{role}_{key}.json",{"protocol_sha256":sha(LOCK),"records":results})
        print(role,key,len(results),sum(r["tokens"] for r in results),flush=True)


def compare(plan):
    rng=np.random.default_rng(plan["seed"])
    summary={}
    comparisons = [(a,b) for a in ROLES[1:] for b in ("dense_parent","transferred_support","kl_budget") if a!=b]
    for domain in plan["data"]:
        rows={}
        for role in ROLES:
            raw=core.panel.read(REPORT/f"{role}_{domain}.json")
            verify(LOCK,raw["protocol_sha256"])
            rows[role]=sorted(raw["records"],key=lambda r:r["id"])
        ref=[(r["id"],r["tokens"]) for r in rows["dense_parent"]]
        if any([(r["id"],r["tokens"]) for r in v]!=ref for v in rows.values()):
            raise ValueError("Prose comparisons are not matched per document and target count")
        count=np.array([n for _,n in ref])
        nll={k:np.array([r["nll"] for r in v]) for k,v in rows.items()}
        draws=rng.integers(0,len(ref),(plan["draws"],len(ref)))
        denom=count[draws].sum(1)
        contrast={}
        for a,b in comparisons:
            delta=nll[a]-nll[b]
            point=float(100*np.expm1(delta.sum()/count.sum()))
            interval=(100*np.expm1(np.quantile(delta[draws].sum(1)/denom,[.025,.975]))).tolist()
            contrast[f"{a}_vs_{b}"]={"change_pct":point,"ci95_pct":interval}
            print(domain,a,b,point,interval,flush=True)
        summary[domain]={"n":len(ref),"tokens":int(count.sum()),"contrasts":contrast}
    write_json(REPORT/"paired.json",{"protocol_sha256":sha(LOCK),"results":summary})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=(*ROLES,"freeze","compare"))
    cli.add_argument("--gpu",type=int,default=2)
    args=cli.parse_args()
    trial=freeze()
    print("locked paired prose comparison",sha(LOCK),flush=True)
    if args.role=="compare":
        compare(trial)
    elif args.role!="freeze":
        with (core.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            device=torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            score(trial,args.role,device)
