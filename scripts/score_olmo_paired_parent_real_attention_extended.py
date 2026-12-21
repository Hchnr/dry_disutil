"""Measure the frozen fitted-plane candidate on inherited PG-19 and six Wiki-40B corpora."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

import eval_olmo_paired_parent_real_attention as candidate
import eval_olmo_vocab_paired_parent as original
import score_olmo_vocab_joint_refit_multilingual as archive
import score_olmo_wmt_bpe as scorer
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from olmo_bpe_weight_trim import compare

ROOT=candidate.REPORT/"extended"
LOCK=ROOT/"protocol.json"
ROLE=candidate.NAME


def freeze():
    if LOCK.exists():
        plan=original.read(LOCK)
        for p,h in plan["checksums"].items():
            original.verify(Path(p),h)
        return plan
    p=original.read(candidate.LOCK)
    q=original.read(candidate.REPORT/"quality.json")
    result=original.read(candidate.RECEIPT)
    original.verify(candidate.LOCK,q["protocol_sha256"])
    original.verify(candidate.RECEIPT,q["checkpoint_sha256"])
    cited=[x for x in q["results"] if x["cohort"]=="difficult_c4" and x["role"]==ROLE and x["reference"]=="teacher"]
    if not q["primary_superiority"] or len(cited)!=1 or cited[0]["upper"]>2.0:
        raise ValueError("The independently reported fresh comparison and difficult C4 gate must pass")
    d=original.read(archive.ROOT/"decision.json")
    original.verify(archive.LOCK,d["plan_sha256"])
    ref=archive.ROOT/"paired_rank384.json"
    original.verify(ref,d["raw_sha256"]["paired_rank384"])
    suite=original.read(archive.LOCK)
    model=result["model"]
    if suite["models"]["paired_rank384"]["files"] != p["student_files"] | {
        "tokenizer.json":model["sha256"]["tokenizer.json"]
    }:
        raise ValueError("Archived reference and empirical candidate did not share the same original setup")
    native=original.read(original.PRIOR_LOCK)["language"]["pg19"]
    docs=Path(native["dir"])/f"{native['task']}.jsonl"
    files=(
        Path(__file__),Path(scorer.__file__),candidate.LOCK,candidate.RECEIPT,candidate.REPORT/"quality.json",
        original.LOCK,original.ROOT/"per_document.csv",original.PRIOR_LOCK,docs,
        archive.LOCK,archive.ROOT/"decision.json",ref,archive.BASE/"paired.csv",archive.BASE/"receipt.json",
        Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/eval_score.py"),
    )
    checksums=suite["checksums"] | {str(x):original.digest(x) for x in files}
    ROOT.mkdir(parents=True,exist_ok=True)
    return original.seal(LOCK,{
        **suite,"models":{"teacher":suite["models"]["teacher"],
                          ROLE:{"path":model["path"],"files":model["sha256"],"encoding":"native",
                                "reindexed":False,"parameters":model["parameters"]}},
        "checksums":checksums,"pg19":native,"pg19_batch":original.BATCH,"pg19_chunk":original.CHUNK,
        "settings":{"bootstrap":10000},"extension":"Exact same native byte-clipped Wiki-40B suite and archived "
                   "teacher, plus original frozen 100 native PG-19 documents. One unchanged artifact. No "
                   "calibration, new fitting or cross-domain model selection.",
    })


@torch.inference_mode()
def evaluate(device):
    plan=freeze()
    loaded=[]
    def once(path,device):
        model=load_paired_parent_vocab(path,device)
        if model.dtype!=torch.bfloat16 or sum(p.numel() for p in model.parameters())!=6849500672:
            raise ValueError("Supplementary scorer reloaded another physical model")
        loaded.append(model)
        return model
    with patch.multiple(scorer,sha256=original.digest,load_checkpoint=once):
        scorer.evaluate(SimpleNamespace(arm=ROLE,device=str(device),plan=LOCK),plan)
    if len(loaded)!=1:
        raise ValueError("Both suites should share one native model instance")
    tok=Tokenizer.from_file(str(Path(plan["models"][ROLE]["path"])/"tokenizer.json"))
    spec=plan["pg19"]
    corpus=list(sequences(Path(spec["dir"]),spec["task"],tok,spec["context"]))
    with olmo_layer_rope(loaded[0]):
        docs=score_task(loaded[0],list(batches(corpus,plan["pg19_batch"])),plan["pg19_chunk"],True)
    if len(docs)!=100:
        raise ValueError("Expected the original 100 PG-19 articles")
    save(ROOT/"pg19.json",{"protocol_sha256":original.digest(LOCK),"records":docs})
    print("PG-19",len(docs),sum(r["tokens"] for r in docs),flush=True)


def report():
    plan=freeze()
    measured=original.read(ROOT/f"{ROLE}.json")
    original.verify(LOCK,measured["plan_sha256"])
    old_rows=original.read(archive.ROOT/"paired_rank384.json")
    original.verify(archive.LOCK,old_rows["plan_sha256"])
    teacher=defaultdict(list)
    with (archive.BASE/"paired.csv").open() as stream:
        for x in csv.DictReader(stream):
            if x["name"]=="teacher":
                teacher[x["locale"]].append({"id":x["id"],"nll":float(x["nll"]),
                                             "tokens":int(x["tokens"]),"bytes":int(x["bytes"])})
    rows=[]
    for locale,spec in plan["corpora"].items():
        data=sorted(measured["corpora"][locale],key=lambda r:r["id"])
        if len(data)!=spec["documents"] or any(x["changed"] or x["tokens"]!=x["native_tokens"] for x in data):
            raise ValueError("Actual native multilingual inputs or token counts have changed")
        for label,refs in (("teacher",teacher[locale]),("rank384",old_rows["corpora"][locale])):
            reference=sorted(refs,key=lambda r:r["id"])
            if any(tuple(x[k] for k in ("id","tokens","bytes"))!=tuple(y[k] for k in ("id","tokens","bytes"))
                   for x,y in zip(data,reference,strict=True)):
                raise ValueError("Unpaired multilingual texts or bytes")
            score,point,lo,hi=compare(data,reference)
            rows.append({"cohort":locale,"metric":"bpb","reference":label,"documents":len(data),
                         "value":score,"change":point,"lower":lo,"upper":hi})
    p=original.read(ROOT/"pg19.json")
    original.verify(LOCK,p["protocol_sha256"])
    with (original.ROOT/"per_document.csv").open() as f:
        past=[x for x in csv.DictReader(f) if x["cohort"]=="pg19"]
    for ref,role in (("teacher","teacher"),("rank384","paired_rank384")):
        docs=[{"id":x["id"],"nll":float(x["nll"]),"tokens":int(x["tokens"])} for x in past if x["role"]==role]
        result,_=original.result_row("pg19",ROLE,ref,p["records"],docs,np.random.default_rng(2026121999),plan)
        rows.append({k:result[k] for k in ("cohort","reference","documents","change","lower","upper")}|
                    {"metric":"ppl","value":float(np.exp(sum(x["nll"] for x in p["records"])/sum(x["tokens"] for x in p["records"])))})
    original.table(ROOT/"summary.csv",rows)
    save(ROOT/"decision.json",{
        "protocol_sha256":original.digest(LOCK),"candidate_construction_sha256":original.digest(candidate.RECEIPT),
        "raw_sha256":{r:original.digest(ROOT/r) for r in (f"{ROLE}.json","pg19.json")},
        "all_six_bpb_upper_at_most_two_percent":all(x["upper"]<=2 for x in rows if x["metric"]=="bpb" and x["reference"]=="teacher"),
        "pg19_teacher_upper_at_most_two_percent":next(x["upper"]<=2 for x in rows if x["cohort"]=="pg19" and x["reference"]=="teacher"),
        "results":rows,
    })
    for row in rows:
        print(row,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run","report","all"))
    cli.add_argument("--device",default="cuda:2")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="run":
        evaluate(torch.device(args.device))
    elif args.action=="report":
        report()
    else:
        evaluate(torch.device(args.device))
        report()
