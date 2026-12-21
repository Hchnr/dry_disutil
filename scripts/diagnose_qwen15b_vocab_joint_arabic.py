"""Compare fixed diagonal and joint candidates on both already-open Arabic sets."""

import bisect
import csv
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

import score_qwen15b_vocab_fisher_columns as diagonal
import score_qwen15b_vocab_joint_columns as joint
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from report_query_frontier import relative, save as write_csv
from score_qwen15b_vocab_subspace import read, token_hash

REPORT=joint.REPORT/"arabic_same_text"
ROLE="ar_ordinary"
SCORER=diagonal.runner.S.scorer


def replay(stage):
    p=stage.OUT/"protocol.json"
    lock=read(p)
    decision=read(stage.OUT/"decision.json")
    if sha256(p)!=decision["protocol_sha256"]:
        raise ValueError("An already scored Arabic protocol changed")
    folder=Path(lock["candidate"]["path"])
    tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    note=lock["new_opus"]["cohorts"][ROLE]
    file=Path(note["publication"]["file"])
    if sha256(file)!=note["publication"]["sha256"]:
        raise ValueError("Pinned Arabic release changed")
    f=pq.ParquetFile(file)
    offsets=[0]
    for i in range(f.num_row_groups):
        offsets.append(offsets[-1]+f.metadata.row_group(i).num_rows)
    groups,docs={},[]
    for row in note["documents"]:
        text=[]
        for i in row["source_row_ids"]:
            j=bisect.bisect_right(offsets,i)-1
            if j not in groups:
                groups[j]=f.read_row_group(j,columns=["translation"]).column(0).to_pylist()
            text.append(groups[j][i-offsets[j]]["ar"].strip())
        ids=tok.encode("\n".join(text),add_special_tokens=False).ids[:512]
        if token_hash(ids)!=row["token_sha256"]:
            raise ValueError("The prior frozen Arabic token sequences changed")
        docs.append((row["id"],ids))
    if len(docs)!=48:
        raise ValueError("Missing already exposed paired data")
    return docs,read(folder/"mapping.json")


def archive(stage):
    with (stage.OUT/"per_document.csv").open() as f:
        return {r["id"]:r for r in csv.DictReader(f) if r["cohort"]==ROLE}


@torch.inference_mode()
def run():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    refs=[stage.OUT/x for stage in (diagonal,joint) for x in ("protocol.json","decision.json","per_document.csv")]
    plan={"source_sha256":{str(p):sha256(p) for p in (*refs,Path(__file__),Path(joint.__file__))},
          "purpose":"Already-open Arabic diagnostic only. Run both published fixed candidates on both sites. "
                 "Fit no coefficients and do not modify any qualification. The same selected nine columns plus Euclidean "
                 "predictor is a controlled transient third arm."}
    lock=REPORT/"protocol.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("The post-decision Arabic comparison changed")
    if not lock.exists():
        save(lock,plan)
    stage={"diagonal":diagonal,"joint":joint}
    inputs={k:replay(v) for k,v in stage.items()}
    known={k:archive(v) for k,v in stage.items()}
    scores={}
    for key in ("diagonal","joint","same_axes_euclidean"):
        exp=diagonal if key=="diagonal" else joint
        model=exp.trial.native(joint.DEVICE)
        if key=="same_axes_euclidean":
            joint.install_control(model)
        scores[key]={name:{x["id"]:x for x in SCORER.score(model,docs,mapping,joint.DEVICE)}
                     for name,(docs,mapping) in inputs.items()}
        del model
    raw,summary=[],[]
    for name,(docs,mapping) in inputs.items():
        group=[]
        for tid,_ in docs:
            original=known[name][tid]
            count=int(original["tokens"])
            if any(c[name][tid]["tokens"]!=count for c in scores.values()):
                raise ValueError("Old and new Arabic scoring lost exact per-item alignment")
            if abs(float(original["nll"])-scores[name][name][tid]["nll"])>1e-4:
                raise ValueError("The actual prior run no longer reproduces Arabic NLL")
            baseline=next(x for x in original if x.startswith(joint.BASE) and x.endswith("_nll"))
            group.append({"cohort":name,"id":tid,"tokens":count,"qualified":float(original[baseline]),
                          **{k:games[name][tid]["nll"] for k,games in scores.items()}})
        raw.extend(group)
        for a,b in (("diagonal","qualified"),("joint","qualified"),("joint","diagonal"),("joint","same_axes_euclidean")):
            def shape(key):
                return [{"id":r["id"],"tokens":r["tokens"],"nll":r[key]} for r in group]
            _,pct,lo,hi=relative(shape(a),shape(b))
            summary.append({"cohort":name,"arm":a,"reference":b,"documents":len(group),
                            "relative_pct":pct,"lo_pct":lo,"hi_pct":hi})
    write_csv(REPORT/"per_document.csv",raw)
    write_csv(REPORT/"summary.csv",summary)
    save(REPORT/"receipt.json",{"protocol_sha256":sha256(lock),"summary_sha256":sha256(REPORT/"summary.csv"),
                               "previous_gate_remains_unchanged":True})
    print(summary,flush=True)


if __name__=="__main__":
    run()
