"""Check whether training on high-KL sites transferred to the frozen short panel."""

import csv
from collections import defaultdict
import fcntl
from pathlib import Path

import numpy as np
import score_qwen15b_ffn_up_tail_kl as exp
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value

OUT=exp.REPORT/"paired_tail_transfer"


def paired_by_position(previous,new):
    def collect(source):
        mapped=defaultdict(list)
        for r in source:
            if r["nll"] is None:
                continue
            key=r["domain"],r["probe_document_one_indexed"]
            mapped[key].append((r["input_position_zero_indexed"],r["input_id"],r["target_id"],
                                r["kl_reference_to_candidate_nats"],r["nll"]))
        return mapped

    old,current=collect(previous),collect(new)
    output=[]
    for (d,j),pairs in old.items():
        updated=current[d,j]
        if any(x[:3]!=y[:3] for x,y in zip(pairs,updated,strict=True)):
            raise ValueError("The two fixed candidates disagree on the actual target map")
        before=np.asarray([x[3] for x in pairs])
        after=np.asarray([x[3] for x in updated])
        top=np.argsort(-before,kind="stable")[:max(1,(len(before)+7)//8)]
        selector=np.zeros(len(pairs),dtype=bool)
        selector[top]=True
        record={"domain":d,"document":j,"targets":len(before),"top_positions":int(selector.sum()),
                "top_original_kl_share":float(before[selector].sum()/before.sum())}
        for name,where in (("all",np.ones(len(before),dtype=bool)),("top",selector),("rest",~selector)):
            record.update({f"{name}_old_KL":float(before[where].mean()),f"{name}_new_KL":float(after[where].mean()),
                           f"{name}_delta_KL":float((after[where]-before[where]).mean())})
        output.append(record)
    return output


@torch.inference_mode()
def run():
    plan,_=exp.freeze()
    refs=(Path(__file__),Path(exp.__file__),exp.REPORT/"plan.json",exp.REPORT/"construction.json",
          exp.REPORT/"static_rank_transfer.json",exp.REPORT/"new_blind_per_position.csv")
    lock={"source_sha256":{str(p):sha256(p) for p in refs},"device":exp.DEVICE,
          "scope":"Already measured 48-document freeze. Descriptive paired mean, top and remaining positions "
                  "by each document's initial compact-model KL to qualified 3.1762%, the same reference as training. "
                  "The rank is 1/8 tokens per document, frozen by the previous packed arm. Original gate unchanged."}
    file=OUT/"protocol.json"
    if file.exists() and exp.read(file)!=lock:
        raise ValueError("Frozen same-tensor tail diagnostic changed")
    save(file,lock)
    seq=exp.VALUES.sequence_inputs(plan["data"]["blind"])
    anchor=load_qwen_rank128_compact_value(plan["start"]["path"],exp.DEVICE,exp.alias.SOURCE.STATE)
    previous=exp.alias.native(exp.DEVICE)
    current=exp.native(exp.DEVICE)
    scores=exp.READOUT.run_reference(anchor,seq,exp.DEVICE)
    old=exp.READOUT.measure(previous,"previous_fixed_alias",exp.DEVICE,seq,scores)
    new=exp.READOUT.measure(current,"tail_trained_alias",exp.DEVICE,seq,scores)
    result=paired_by_position(old,new)
    raw=OUT/"per_document.csv"
    with raw.open("w") as stream:
        table=csv.DictWriter(stream,fieldnames=list(result[0]))
        table.writeheader()
        table.writerows(result)
    exp.alias.SOURCE.DEPTH.prior.csv_save(OUT/"per_position.csv",old+new)
    summary={}
    for d,rows in plan["data"]["blind"].items():
        group=[x for x in result if x["domain"]==d]
        tails={}
        rng=np.random.default_rng(20261220)
        source_groups=[np.asarray([i for i,r in enumerate(rows) if r["source"]==source])
                       for source in sorted({r["source"] for r in rows})]
        samples=np.concatenate([rng.choice(source,(10000,len(source))) for source in source_groups],axis=-1)
        for part in ("all","top","rest"):
            deltas=np.asarray([x[f"{part}_delta_KL"] for x in group])
            tails[part]={"previous_KL_mean":sum(x[f"{part}_old_KL"] for x in group)/len(group),
                         "candidate_KL_mean":sum(x[f"{part}_new_KL"] for x in group)/len(group),
                         "candidate_minus_previous_KL":float(deltas.mean()),
                         "paired_95ci":np.quantile(deltas[samples].mean(-1),[.025,.975]).tolist(),
                         "docs_improved":int((deltas<0).sum())}
        summary[d]={"documents":len(group),"initial_top_KL_share_mean":sum(x["top_original_kl_share"] for x in group)/len(group),
                    "paired_parts":tails}
    save(OUT/"summary.json",{"protocol_sha256":sha256(file),"raw_document_sha256":sha256(raw),
                             "raw_position_sha256":sha256(OUT/"per_position.csv"),"domains":summary})
    print(summary,flush=True)


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
