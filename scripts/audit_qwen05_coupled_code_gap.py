"""Decompose the remaining C4/EWT gap in the unchanged frozen physical candidate."""

import argparse
from pathlib import Path

import torch

from scripts import audit_qwen05_visible_support_gap as common
from scripts import eval_qwen05_coupled_code_softmax as exact
from scripts.ifeval_run import sha, verify

REPORT=exact.ROOT/"matched_visible_gap"


@torch.inference_mode()
def run(gpu):
    base=exact.base
    p=base.read(exact.LOCK)
    construction=base.read(exact.ROOT/"construction.json")
    native=base.read(exact.ROOT/"summary.json")
    physical=construction["models"][exact.EXACT]
    origin=exact.ROOT/"per_document.json"
    verify(exact.LOCK,native["protocol_sha256"])
    verify(origin,native["raw_sha256"])
    outputs=base.read(origin)["actual"]
    visibility=p["models"]["native49k"]
    location=Path(visibility["path"])
    for name,h in visibility["graphs_sha256"].items():
        verify(location/name,h)
    graph,_=exact.broad.mix.old.load_visible_qwen(location)
    mapping=list(map(int,graph.student_to_graph_ids))
    if len(set(mapping))!=len(mapping) or mapping[visibility["boundary_id"]]!=151643:
        raise ValueError("Original native and forced boundary IDs differ")
    section={d:p["docs"][d] for d in ("c4","ewt")}
    REPORT.mkdir(parents=True,exist_ok=True)
    lock={"old_source_sha256":sha(exact.LOCK),"evaluated_entity_sha256":physical["manifest_sha256"],
          "immutable_previous_scores":sha(origin),"code_sha256":sha(Path(__file__)),"prior_diagnostic_sha256":sha(Path(common.__file__)),
          "document_ids":{d:[r["id"] for r in rows] for d,rows in section.items()},
          "method":"Post-hoc fixed order: exact candidate native, substitute actual native49k BPE IDs, "
                   "then restrict same real BF16 logits to its visible support. The final comparison is "
                   "to prior actual physical 49k numeric outcomes on exactly those same bytes. No fit or selection."}
    base.seal(REPORT/"protocol.json",lock)
    dev=f"cuda:{gpu}"
    merged={}
    with exact.odds.parent.lease(gpu):
        model=exact.packed.load_compact(Path(physical["path"]),dev)
        data=exact.transfer.rate.encodings({"models":p["models"],"docs":section})
        allowed=torch.tensor(mapping,device=dev)
        for domain,rows in data.items():
            main=outputs[exact.EXACT][domain]
            visible=outputs["native49k"][domain]
            out=[]
            for row,x,y in zip(rows,main,visible,strict=True):
                if row["id"]!=x["id"] or row["id"]!=y["id"] or x["bytes"]!=y["bytes"] or x["bytes"]!=row["bytes"]:
                    raise ValueError("Candidate and actual baseline raw matched coordinates changed")
                if len(row["teacher"])!=x["tokens"] or len(row["native49k"])!=y["tokens"]:
                    raise ValueError("The enforced graph re-encoded a different token inventory")
                observed,cond=common.score(model,[mapping[i] for i in row["native49k"]],dev,151643,allowed,
                                           torch.tensor(row["native49k"],device=dev))
                out.append({"id":row["id"],"bytes":row["bytes"],"full_tokens":x["tokens"],"visible_tokens":y["tokens"],
                            "full_native":x["nll"],"full_on_49k_tokens":observed,"full_on_49k_support":cond,"actual_49k":y["nll"]})
            merged[domain]=out
            print("Fixed no-fit 49k decomposition",domain,len(out),flush=True)
    base.seal(REPORT/"per_document.json",merged)
    summary=common.summarize(merged)
    base.seal(REPORT/"result.json",{"protocol_sha256":sha(REPORT/"protocol.json"),
              "raw_sha256":sha(REPORT/"per_document.json"),"domains":summary})
    print("New current-frontier matched-support decomposition",summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,default=5)
    args=p.parse_args()
    torch.set_num_threads(6)
    run(args.gpu)
