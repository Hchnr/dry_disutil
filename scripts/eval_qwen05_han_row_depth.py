"""Extend the fixed 49k Han vocabulary exchange, preserving all older physical IDs."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from math import log
from pathlib import Path
import shutil
import unicodedata

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tokenizers import AddedToken, Tokenizer

from scripts import eval_qwen05_han_bpe_row_exchange as four
from scripts import eval_qwen05_visible_han_exchange_control as vfour
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.verify_qwen05_smollm2_mapping_reload import load_visible_qwen

ROOT=four.ROOT/"depth8192"
WORK=four.WORK/"depth8192"
LOCK=ROOT/"protocol.json"
SIZE,FIRST,GOAL=four.base.SIZE,4096,8192
DATA=four.CORPORA|{"opus_ar":Path("data/opus100_context_rebalanced_fresh/ar.jsonl")}
ROLES=("teacher","smol_base","cross4","cross8","native4","native8")
read,seal=four.read,four.seal


def arabic(ch):
    v=ord(ch)
    return 0x0600<=v<=0x06FF or 0x0750<=v<=0x077F or 0x08A0<=v<=0x08FF


def assemble(past,old_native):
    _,_,q,sm,qa,sa=four.base.vocabularies()
    qbyte={i:four.base.payload(w)for w,i in q.items()}
    smbyte={i:four.base.payload(w)for w,i in sm.items()if w not in sa}
    a,b=set(qbyte.values()),set(smbyte.values())
    old_rows=past["replacement_rows"]
    old_sm={r["physical_id"]for r in old_rows}
    old_q={r["qwen_id"]for r in old_rows}
    lex=[]
    for i,u in sorted(qbyte.items()):
        if u in b:
            continue
        try:
            word=u.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if word and all(four.calibration.han(c)for c in word):
            lex.append((i,word))
    if [x["qwen_id"]for x in old_rows]!=[i for i,_ in lex[:FIRST]]:
        raise ValueError("The original 4096 prescribed lexical source priority must be a strict prefix")
    target_tail=sorted((i for i,u in smbyte.items()if len(u)>1 and u.isascii() and u not in a and i not in old_sm),reverse=True)
    native_tail=sorted((i for i in old_native if i in qbyte and len(qbyte[i])>1 and qbyte[i].isascii()and qbyte[i]not in b),reverse=True)
    native_set=set(old_native)
    count=0
    for i,_ in lex[FIRST:GOAL]:
        need=int(i not in native_set)
        if count==len(target_tail) or need>len(native_tail):
            break
        count+=1
        if need:
            native_tail.pop(0)
    native_tail=sorted((i for i in old_native if i in qbyte and len(qbyte[i])>1 and qbyte[i].isascii()and qbyte[i]not in b),reverse=True)
    if count==0:
        raise ValueError("No independent next Han tranche is physically possible")
    offered=lex[FIRST:FIRST+count]
    native_new=sorted(i for i,_ in offered if i not in native_set)
    native_replace=dict(zip(native_tail[:len(native_new)],native_new,strict=True))
    native_ids=[native_replace.get(i,i)for i in old_native]
    if len(set(native_ids))!=SIZE or not (old_q|{x[0]for x in offered}).issubset(native_ids):
        raise ValueError("The native deeper control must retain the original 4096 and add the same next prefix")
    new_rows=[]
    for j,((i,word),slot)in enumerate(zip(offered,sorted(target_tail[:count]),strict=True)):
        new_rows.append({"qwen_id":i,"text":word,"physical_id":slot,"promoted_graph_id":SIZE+FIRST+j})
    return {"target_additions":new_rows,"native_ids":native_ids,"native_added_ids":native_new,
            "native_removed_ids":list(native_replace), "total_han_prefix":FIRST+count,
            "remaining_cross_eligible_before_extension":len(target_tail),
            "remaining_native_eligible_before_extension":len(native_tail),
            "next_han_already_on_native":count-len(native_new)}


def freeze():
    if LOCK.exists():
        p=read(LOCK)
        for name,digest in p["sources"].items():
            verify(Path(name),digest)
        return p
    previous=read(four.LOCK)
    qcontrol=read(vfour.LOCK)
    cross=read(four.ROOT/"artifacts.json")["students"]["direct"]
    native=read(vfour.ROOT/"artifact.json")
    old_map=Path(cross["path"])/"row_exchange.json"
    old_vis=Path(native["checkpoint_path"])/"visibility.json"
    verify(old_map,cross["row_exchange_sha256"])
    verify(old_vis,native["visibility_sha256"])
    baseline={"teacher":previous["models"]["qwen_teacher"],"smol_base":previous["models"]["smol_mean"],
              "cross4":cross,"native4":native|{"path":native["checkpoint_path"],"boundary_id":native["qwen_boundary_id"]}}
    prior=[r for path,fields in ((four.base.LOCK,("docs",)),(four.audit.LOCK,("docs",)),(four.calibration.LOCK,("fit","holdout")),
                                 (four.LOCK,("docs",))) for tag in fields for domain in read(path)[tag].values()for r in domain]
    olds={row["id"]for row in prior}
    key=lambda text:four.audit.normalize(text.encode("utf-8")[:128].decode("utf-8",errors="ignore"))
    seen={key(row["text"])for row in prior}
    _,_,_,_,qa,sa=four.base.vocabularies()
    literal=list(qa.keys()|sa.keys())
    docs,removed={},{}
    for domain,path in DATA.items():
        eligible,why=[],Counter()
        rows=[json.loads(line)for line in path.read_text().splitlines()]
        for row in sorted(rows,key=lambda r:sha256(f"han8192-depth-v1/{domain}/{r['id']}".encode()).digest()):
            t=row["text"].encode("utf-8")[:four.base.BYTE_CAP].decode("utf-8",errors="ignore")
            normalized_prefix=key(t)
            if row["id"]in olds or normalized_prefix in seen:
                why["previous_or_exact_normalized_prefix"]+=1
                continue
            if (len(t.encode("utf-8"))<128 or unicodedata.normalize("NFC",t)!=t or any(c in t for c in literal)
                    or (domain.endswith("_zh") and sum(four.calibration.han(c)for c in t)<20)
                    or (domain=="opus_ar"and sum(arabic(c)for c in t)<20)):
                why["short_nfc_control_or_script"]+=1
                continue
            if len(eligible)<16:
                eligible.append({"id":row["id"],"text":t,"bytes":len(t.encode("utf-8"))})
                seen.add(normalized_prefix)
        if len(eligible)!=16:
            raise ValueError(f"No independently held out rows for {domain}: {len(eligible)}")
        docs[domain],removed[domain]=eligible,dict(why)
    mapping=assemble(read(old_map),read(old_vis)["student_to_graph_ids"])
    assert qcontrol["rows"]==read(old_vis)["student_to_graph_ids"]
    files=(Path(__file__),Path(four.__file__),Path(vfour.__file__),four.LOCK,vfour.LOCK,four.base.LOCK,four.audit.LOCK,
           four.calibration.LOCK,old_map,old_vis,four.ROOT/"artifacts.json",vfour.ROOT/"artifact.json",
           four.base.SOURCE/"tokenizer.json",four.base.TARGET/"tokenizer.json",*DATA.values())
    p={"sources":{str(f):sha(f)for f in files},"docs":docs,"excluded":removed,"baseline_artifacts":baseline,
       "mapping":mapping,"roles":ROLES,"calibration_tokens":0,"common_budget":401938304,
       "rule":"The old 4096 is a strict prefix of the shared native Qwen pure Han priority. Extend it with the next "
              "active eligible source IDs up to 8192 subject to available nonshared ASCII compound rows in both "
              "4k physical endpoints. Keep every first-tranche physical and virtual coordinate unchanged. "
              "The highest still present eligible ASCII IDs pay for the added rows, with already visible native "
              "teacher Han IDs not charged twice. No pre-existing non-ASCII, controls, or present single bytes removed.",
       "decision":"Compare each deeper candidate with its own 4096 predecessor in both same-text Chinese domains, "
                  "and quantify paired differences in the two English domains and the unseen Arabic-script domain. "
                  "A strict joint improvement requires both Chinese upper CI <0 and every English/Arabic upper "
                  "difference <=+0.02 BPB. No prior scores were read for selecting docs, weights, or thresholds."}
    ROOT.mkdir(parents=True,exist_ok=True)
    seal(LOCK,p)
    print("nested row-depth lock",sha(LOCK),mapping["total_han_prefix"],
          mapping["remaining_cross_eligible_before_extension"],mapping["remaining_native_eligible_before_extension"],flush=True)
    return read(LOCK)


def write_export(p,tag,source,old,folder,weights,ids,dst_rows):
    W=four.base.EMBED
    folder.mkdir(parents=True,exist_ok=True)
    for n in ("config.json","generation_config.json"):
        shutil.copyfile(old/n,folder/n)
    updated=weights[W].clone()
    dst=torch.tensor(dst_rows)
    teachers=torch.tensor(ids)
    target=folder/"model.safetensors"
    updated[dst]=source[W][teachers]
    if not target.exists():
        save_file(weights|{W:updated},target,metadata={"format":"pt"})
    actual=load_file(target)
    if (actual.keys()!=weights.keys() or not torch.equal(actual[W].view(torch.int16),updated.view(torch.int16))
            or any(not torch.equal(actual[n].view(torch.int16),weights[n].view(torch.int16))for n in weights if n!=W)
            or sum(w.numel()for w in actual.values())!=p["common_budget"] or "lm_head.weight"in actual):
        raise ValueError(f"{tag} physical model changed outside the prescribed original slots")
    return {"path":str(folder),"model_sha256":sha(target),"parameters":p["common_budget"],"changed_physical_rows":len(dst_rows),
            "bitwise_inherited_physical_rows":SIZE-len(dst_rows),"bitwise_unchanged_non_vocab_tensors":len(weights)-1,
            "boundary_id":p["baseline_artifacts"][tag.replace("8","4")]["boundary_id"]}


def export(p):
    previous=p["baseline_artifacts"]
    ans={}
    full_path=four.base.SOURCE/"model.safetensors"
    verify(full_path,previous["teacher"]["model_sha256"])
    source=load_file(full_path)
    mapping=p["mapping"]
    for tag in ("cross8","native8"):
        old_asset=previous[tag.replace("8","4")]
        old=Path(old_asset["path"])
        verify(old/"model.safetensors",old_asset["model_sha256"])
        weights=load_file(old/"model.safetensors")
        folder=WORK/tag
        folder.mkdir(parents=True,exist_ok=True)
        if tag=="cross8":
            for n,k in (("original_graph.json","original_graph_sha256"),("promoted_graph.json","promoted_graph_sha256"),
                        ("row_exchange.json","row_exchange_sha256")):
                verify(old/n,old_asset[k])
            new=mapping["target_additions"]
            old_policy=read(old/"row_exchange.json")
            original_count=len(old_policy["replacement_rows"])
            extended=Tokenizer.from_file(str(old/"promoted_graph.json"))
            if extended.add_tokens([AddedToken(r["text"],single_word=False,lstrip=False,rstrip=False,normalized=False,special=False)
                                     for r in new])!=len(new):
                raise ValueError("Nested Rust overlay failed to append exactly the new count")
            if any(extended.token_to_id(r["text"])!=r["promoted_graph_id"]for r in old_policy["replacement_rows"]+new):
                raise ValueError("A physical/virtual coordinate from the first overlay was renumbered")
            overlay=old_policy|{"nested_parent_plan_sha256":old_policy["plan_sha256"],"plan_sha256":sha(LOCK),
                               "replacement_rows":old_policy["replacement_rows"]+new}
            seal(folder/"row_exchange.json",overlay)
            shutil.copyfile(old/"original_graph.json",folder/"original_graph.json")
            extended.save(str(folder/"promoted_graph.json"))
            rows,ids=[r["physical_id"]for r in new],[r["qwen_id"]for r in new]
            if set(rows)&{r["physical_id"]for r in old_policy["replacement_rows"]}or original_count!=FIRST:
                raise ValueError("Nested cross-tokenizer exchange failed the unchanged first-tranche physical receipt")
            graphs=("row_exchange.json","original_graph.json","promoted_graph.json")
        else:
            verify(old/"visibility.json",old_asset["visibility_sha256"])
            verify(old/"merge_graph.json",old_asset["original_graph_sha256"])
            ids_in=read(old/"visibility.json")["student_to_graph_ids"]
            native=mapping["native_ids"]
            rows=[i for i,(a,b)in enumerate(zip(ids_in,native,strict=True))if a!=b]
            ids=[native[i]for i in rows]
            if len(rows)!=len(mapping["native_added_ids"]):
                raise ValueError("Old native geometry did not remain fixed")
            seal(folder/"visibility.json",{"student_to_graph_ids":native})
            shutil.copyfile(old/"merge_graph.json",folder/"merge_graph.json")
            graphs=("visibility.json","merge_graph.json")
        ans[tag]=write_export(p,tag,source,old,folder,weights,ids,rows)|{
                "persisted_tokenizer_sha256":{n:sha(folder/n)for n in graphs}}
        print("nested physical export",tag,len(rows),ans[tag]["model_sha256"][:12],flush=True)
        del weights
    seal(ROOT/"artifacts.json",{"protocol_sha256":sha(LOCK),"candidates":ans})
    return ans


def make_inputs(p,new):
    _,_,q,s,qa,sa=four.base.vocabularies()
    qbytes={i:four.base.payload(t)for t,i in q.items()}
    sbytes={i:four.base.payload(t)for t,i in s.items()if t not in sa}
    qt=Tokenizer.from_file(str(four.base.SOURCE/"tokenizer.json"))
    st=Tokenizer.from_file(str(four.base.TARGET/"tokenizer.json"))
    crossed,visible={},{}
    for n in ("cross4","native4","cross8","native8"):
        path=Path((p["baseline_artifacts"]|new)[n]["path"])
        if n.startswith("cross"):
            crossed[n]=four.HanExchangeBPE(path)
        else:
            v,original=load_visible_qwen(path)
            visible[n]=(v,original,{i:qbytes[j]for i,j in enumerate(v.student_to_graph_ids)if j in qbytes})
    inputs,segmentation={},{}
    for d,docs in p["docs"].items():
        inputs[d]=[]
        summary={k:Counter()for k in ROLES}
        for row in docs:
            x=row["text"]
            qi,_=four.base.segment(x,lambda t:qt.encode(t,add_special_tokens=False).ids,qbytes)
            char_edges=set(np.cumsum([len(c.encode("utf-8"))for c in x]).tolist())
            record={"id":row["id"],"bytes":row["bytes"]}
            for tag in ROLES:
                if tag=="teacher":
                    b=qi
                    edges=np.cumsum([len(qbytes[i])for i in b]).tolist()
                elif tag=="smol_base":
                    b,edges=four.base.segment(x,lambda t:st.encode(t,add_special_tokens=False).ids,sbytes)
                elif tag in crossed:
                    t=crossed[tag]
                    b,edges=four.base.segment(x,t.encode,t.physical_bytes)
                else:
                    v,q0,vb=visible[tag]
                    b,edges=four.base.segment(x,lambda t:v.encode(t,add_special_tokens=False).ids,vb)
                    if q0.encode(x,add_special_tokens=False).ids!=qi or v.graph_ids(x)!=qi:
                        raise ValueError("Native Qwen graph segmentation changed rather than the permitted visible result")
                record[tag]=b
                summary[tag].update(tokens=len(b),internal_edges=len(edges)-1,
                                    edges_inside_utf8_codepoint=sum(k not in char_edges for k in edges[:-1]))
            inputs[d].append(record)
        segmentation[d]={k:dict(v)for k,v in summary.items()}
    seal(ROOT/"segmentation.json",{"protocol_sha256":sha(LOCK),"metrics":segmentation})
    return inputs


def finish(result,p):
    rng=np.random.default_rng(20261219)
    score={}
    for d,docs in p["docs"].items():
        ids=[r["id"]for r in docs]
        bytes_=np.array([r["bytes"]for r in docs])
        ix=rng.integers(0,len(docs),(10000,len(docs)))
        nll={}
        for tag in ROLES:
            seq=result[tag][d]
            if [q["bytes"]for q in seq]!=bytes_.tolist()or [q["id"]for q in seq]!=ids:
                raise ValueError("Frozen independent same-raw-byte alignment failed")
            nll[tag]=np.array([q["nll"]for q in seq])
        def diff(a,b):
            x=nll[a]-nll[b]
            return {"point":float(x.sum()/(log(2)*bytes_.sum())),
                    "ci95":np.quantile(x[ix].sum(1)/(log(2)*bytes_[ix].sum(1)),[.025,.975]).tolist()}
        score[d]={"bpb":{k:float(v.sum()/(log(2)*bytes_.sum()))for k,v in nll.items()},
                  "cross8_minus_cross4":diff("cross8","cross4"),"native8_minus_native4":diff("native8","native4"),
                  "cross8_minus_native8":diff("cross8","native8"),
                  "cross8_minus_teacher":diff("cross8","teacher"),"native8_minus_teacher":diff("native8","teacher")}
    joint={k:all(v[f"{k}8_minus_{k}4"]["ci95"][1]<(0 if d.endswith("_zh")else .020)for d,v in score.items())for k in ("cross","native")}
    seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"score_sha256":sha(ROOT/"per_document.json"),
          "physical_artifacts_sha256":sha(ROOT/"artifacts.json"),"segmentation_sha256":sha(ROOT/"segmentation.json"),
          "primary_gate_vs_previous_depth":joint,"domains":score,"assessment_body_forwards":sum(len(x)for x in p["docs"].values())*len(ROLES),
          "assessment_input_tokens":{k:sum(r["tokens"]for v in docs.values()for r in v)for k,docs in result.items()},
          "construction_calibration_tokens":0,"construction_model_forward_calls":0,"construction_backward_calls":0})
    print("independent 4k vs nested Han depth",joint,sha(ROOT/"summary.json"),flush=True)


def run(gpu):
    p=freeze()
    WORK.mkdir(parents=True,exist_ok=True)
    new=export(p)
    docs=make_inputs(p,new)
    assets=p["baseline_artifacts"]|new
    device=f"cuda:{gpu}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        values={}
        for tag in ROLES:
            receipt=assets[tag]
            path=Path(receipt["path"])
            verify(path/"model.safetensors",receipt["model_sha256"])
            net=load_checkpoint(path,device)
            if (net.get_input_embeddings().weight is not net.get_output_embeddings().weight
                    or net.get_input_embeddings().weight.dtype!=torch.bfloat16
                    or sum(w.numel()for w in net.parameters())!=receipt["parameters"]):
                raise ValueError("Wrong resumed native model or physical parameter count")
            values[tag]=four.base.evaluate(net,docs,receipt["boundary_id"],tag,device)
            print("fresh matched document rows complete",tag,flush=True)
            del net
            torch.cuda.empty_cache()
    seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"rows":values})
    finish(values,p)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--gpu",type=int,default=5)
    args=a.parse_args()
    torch.set_num_threads(4)
    run(args.gpu)
