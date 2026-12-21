"""Add a matched Qwen-visible Han capacity control to the frozen row exchange."""

import argparse
import fcntl
from math import log
from pathlib import Path
import shutil

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from scripts import eval_qwen05_han_bpe_row_exchange as han
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.verify_qwen05_smollm2_mapping_reload import load_visible_qwen

ROOT=han.ROOT/"same_han_visible_control"
WORK=han.WORK/"same_han_visible_control"
LOCK=ROOT/"protocol.json"


def freeze():
    main=han.read(han.LOCK)
    if LOCK.exists():
        p=han.read(LOCK)
        for path,digest in p["sources"].items():
            verify(Path(path),digest)
        return main,p
    original=main["models"]["qwen_visible"]
    root=Path(original["path"])
    rec=han.read(han.ROOT/"artifacts.json")["students"]["direct"]
    exchange=Path(rec["path"])/"row_exchange.json"
    verify(exchange,rec["row_exchange_sha256"])
    requested={r["qwen_id"]for r in han.read(exchange)["replacement_rows"]}
    visible=han.read(root/"visibility.json")["student_to_graph_ids"]
    if len(requested)!=han.EXCHANGES or len(visible)!=han.base.SIZE or len(set(visible))!=han.base.SIZE:
        raise ValueError("Original graphed control or requested set changed")
    q,s,qv,sv,qa,sa=han.base.vocabularies()
    byte={i:han.base.payload(word)for word,i in qv.items()}
    target={han.base.payload(word)for word in sv if word not in sa}
    omitted=sorted(requested-set(visible))
    candidates=sorted((i for i in visible if i in byte and len(byte[i])>1 and byte[i].isascii() and byte[i]not in target),
                      reverse=True)
    if len(candidates)<len(omitted):
        raise ValueError("Not enough high-ID, Smol-absent ASCII visible rows for the frozen exchange")
    replace=dict(zip(candidates[:len(omitted)],omitted,strict=True))
    slots=[replace.get(i,i)for i in visible]
    if any(x not in slots for x in requested) or len(set(slots))!=han.base.SIZE:
        raise ValueError("New visible control does not share the same full set of Qwen Han spans")
    kept=set(visible)-set(replace)
    if not {a["id"]for a in qa.values()}.issubset(kept) or any(i not in kept for i in visible if i in byte and (
        len(byte[i])==1 or not byte[i].isascii())):
        raise ValueError("Visible control removed protected byte rows or non-ASCII lexical rows")
    files=(Path(__file__),Path(han.__file__),han.LOCK,han.ROOT/"artifacts.json",han.ROOT/"per_document.json",exchange,
           root/"visibility.json",root/"merge_graph.json",root/"config.json",root/"generation_config.json",
           Path(load_visible_qwen.__code__.co_filename),han.base.SOURCE/"tokenizer.json",han.base.TARGET/"tokenizer.json")
    p={"sources":{str(f):sha(f)for f in files},"main_protocol_sha256":sha(han.LOCK),"parameters":original["parameters"],
       "existing_requested_han_rows":len(requested)-len(omitted),"requested_han_rows":len(requested),
       "eligible_native_smol_absent_ascii_rows":len(candidates),"changed_physical_rows":len(omitted),
       "rows":slots,"requested_han_ids":sorted(requested),
       "removed_native_qwen_ids":list(replace),"added_native_qwen_ids":omitted,"original":original,
       "rule":"Promote the exact same previously frozen 4,096 Qwen Han IDs. Deduct IDs that are already visible, "
              "replace the same number of highest-Qwen-ID currently visible ordinary multi-byte ASCII rows absent "
              "from the Smol lexical bytes. All original controls, existing non-ASCII, and single bytes are retained. "
              "Use each removed row's physical index, preserving original storage IDs for all other entries. "
              "Rust source Qwen BPE and original shortest visible decomposition shape are unchanged. "
              "This additional comparison is evaluated against the existing raw receipts on the identical 96 cases; "
              "it changes no earlier weights, data, scores or gate."}
    ROOT.mkdir(parents=True,exist_ok=True)
    han.seal(LOCK,p)
    print("same-Han Qwen-visible control locked",sha(LOCK),len(omitted),flush=True)
    return main,han.read(LOCK)


def export(main,p):
    source=han.base.SOURCE/"model.safetensors"
    base=Path(p["original"]["path"])
    verify(base/"model.safetensors",p["original"]["model_sha256"])
    verify(source,main["models"]["qwen_teacher"]["model_sha256"])
    parent=load_file(base/"model.safetensors")
    full=load_file(source)
    tensor=han.base.EMBED
    orig=han.read(base/"visibility.json")["student_to_graph_ids"]
    rows=torch.tensor(p["rows"])
    old=torch.tensor(orig)
    changed=rows!=old
    expected=full[tensor].index_select(0,rows)
    if not torch.equal(expected[~changed].view(torch.int16),parent[tensor][~changed].view(torch.int16)):
        raise ValueError("Visible retained Qwen rows differ")
    WORK.mkdir(parents=True,exist_ok=True)
    for k in ("config.json","generation_config.json","merge_graph.json"):
        shutil.copyfile(base/k,WORK/k)
    han.seal(WORK/"visibility.json",{"student_to_graph_ids":p["rows"]})
    path=WORK/"model.safetensors"
    if not path.exists():
        save_file(parent|{tensor:expected},path,metadata={"format":"pt"})
    actual=load_file(path)
    if (parent.keys()!=actual.keys() or not torch.equal(actual[tensor].view(torch.int16),expected.view(torch.int16))
            or any(not torch.equal(actual[k].view(torch.int16),parent[k].view(torch.int16))for k in actual if k!=tensor)
            or sum(w.numel()for w in actual.values())!=p["parameters"] or "lm_head.weight"in actual):
        raise ValueError("On-disk Qwen-visible-Han body/physical one-table identity failed")
    result={"protocol_sha256":sha(LOCK),"checkpoint_path":str(WORK),"parameters":p["parameters"],
            "model_sha256":sha(path),"original_graph_sha256":sha(WORK/"merge_graph.json"),
            "visibility_sha256":sha(WORK/"visibility.json"),"bitwise_body_tensors":len(parent)-1,
            "unchanged_physical_rows":int((~changed).sum()),"modified_physical_rows":int(changed.sum()),
            "qwen_boundary_id":p["original"]["boundary_id"]}
    han.seal(ROOT/"artifact.json",result)
    return result


def tokenize(main,p):
    tok,original=load_visible_qwen(WORK)
    _,_,qv,_,_,_=han.base.vocabularies()
    reference={i:han.base.payload(w)for w,i in qv.items()}
    visible={i:reference[j]for i,j in enumerate(tok.student_to_graph_ids)if j in reference}
    native_han={i for i,j in enumerate(tok.student_to_graph_ids)if j in set(p["requested_han_ids"])}
    doc,counts={},{}
    for d,rows in main["docs"].items():
        coll=[]
        for r in rows:
            t=r["text"]
            ids,edges=han.base.segment(t,lambda x:tok.encode(x,add_special_tokens=False).ids,visible)
            if tok.graph_ids(t)!=original.encode(t,add_special_tokens=False).ids or max(ids)>=han.base.SIZE:
                raise ValueError("The inherited graph itself must reproduce native Qwen segmentation")
            char_edges=set(np.cumsum([len(c.encode("utf-8"))for c in t]).tolist())
            coll.append({"id":r["id"],"bytes":r["bytes"],"same_han_visible":ids,
                         "internal_boundaries":len(edges)-1,"intra_utf8_boundaries":sum(z not in char_edges for z in edges[:-1]),
                         "promoted_han_targets":sum(i in native_han for i in ids)})
        doc[d]=coll
        counts[d]={k:sum(x[k]for x in coll)for k in ("internal_boundaries","intra_utf8_boundaries","promoted_han_targets")}
        counts[d]["total_tokens"]=sum(len(x["same_han_visible"])for x in coll)
    han.seal(ROOT/"segmentation.json",{"protocol_sha256":sha(LOCK),"counts":counts})
    return doc


def summarize(main,result):
    older=han.read(han.ROOT/"per_document.json")
    verify(han.LOCK,older["protocol_sha256"])
    groups={}
    rng=np.random.default_rng(20261219)
    for domain,raw in result.items():
        a=np.array([r["nll"]for r in raw])
        n=np.array([r["bytes"]for r in raw])
        ids=[r["id"]for r in raw]
        ix=rng.integers(0,len(raw),(10000,len(raw)))
        comps={}
        for role in ("teacher","visible","smol_base","direct_enabled","composed_enabled"):
            old=older["rows"][role][domain]
            if [x["id"]for x in old]!=ids or [x["bytes"]for x in old]!=n.tolist():
                raise ValueError("Additional native visible comparison lost the identity pairing")
            b=np.array([r["nll"]for r in old])
            d=a-b
            comps[role]={"reference_bpb":float(b.sum()/(log(2)*n.sum())),
                         "new_minus_reference_bpb":float(d.sum()/(log(2)*n.sum())),
                         "ci95_bpb":np.quantile(d[ix].sum(1)/(log(2)*n[ix].sum(1)),[.025,.975]).tolist()}
        groups[domain]={"bpb":float(a.sum()/(log(2)*n.sum())),"documents":len(raw),"comparisons":comps}
    han.seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"per_document_sha256":sha(ROOT/"per_document.json"),
             "old_raw_sha256":sha(han.ROOT/"per_document.json"),"artifact_sha256":sha(ROOT/"artifact.json"),
             "metrics":groups,"calibration_texts":0,"native_body_forwards":sum(len(x)for x in result.values())})
    print("same-Han Qwen-visible raw measurement",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(index):
    main,p=freeze()
    rec=export(main,p)
    docs=tokenize(main,p)
    device=f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        model=load_checkpoint(WORK,device)
        a=model.get_input_embeddings().weight
        if a is not model.get_output_embeddings().weight or a.dtype!=torch.bfloat16 or sum(x.numel()for x in model.parameters())!=rec["parameters"]:
            raise ValueError("Native visible-Han stock Qwen does not have the expected exact shape or tied parameter")
        actual=han.base.evaluate(model,docs,rec["qwen_boundary_id"],"same_han_visible",device)
    han.seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"docs":actual})
    summarize(main,actual)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--gpu",type=int,default=5)
    args=a.parse_args()
    torch.set_num_threads(4)
    run(args.gpu)
