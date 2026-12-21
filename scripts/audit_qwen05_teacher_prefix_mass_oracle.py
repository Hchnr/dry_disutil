"""Post-fit diagnostic: transfer exact same-byte teacher group mass with student group-internal odds fixed."""

import argparse
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from scripts import fit_qwen05_aligned_byte_prefix_readout as study
from scripts import verify_qwen05_aligned_readout_release as deployment
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

ROOT=study.ROOT/"teacher_mass_oracle"
LOCK=ROOT/"protocol.json"
SEED=20261219


def freeze():
    source=study.freeze()
    if LOCK.exists():
        initial=study.read(LOCK)
        verify(study.LOCK,initial["source_plan_sha256"])
        verify(study.ROOT/"summary.json",initial["previous_outcome_sha256"])
        verify(study.ROOT/"primary_release_receipt.json",initial["deployment_receipt_sha256"])
        if sha(Path(__file__))!=initial["new_source_sha256"]:
            verify(study.WORK/"original_oracle_runner.py",initial["new_source_sha256"])
            study.seal(ROOT/"runtime_api_recovery.json",{"oracle_protocol_sha256":sha(LOCK),
                      "first_exec":69025,"new_runner_sha256":sha(Path(__file__)),
                      "correction":"Pass the lexical byte table and student tokenizer to the originally declared grouping API. "
                                   "First call stopped before selecting a window or opening a GPU. No scope change."})
        return source
    contenders={"source_plan_sha256":sha(study.LOCK),"previous_outcome_sha256":sha(study.ROOT/"summary.json"),
        "deployment_receipt_sha256":sha(study.ROOT/"primary_release_receipt.json"),"new_source_sha256":sha(Path(__file__)),
        "scope":"Only the already frozen independent evaluation documents. Select first eight by a new fixed hash "
                "per domain without score access, eight same-byte boundary anchors per document (up to four "
                "early <=128 bytes). Explicitly replace all student next-byte group probabilities "
                "with the real teacher's probabilities at the identical UTF-8 byte-prefix. Within-group odds remain "
                "exactly unchanged. This uses a live teacher only as a post-fit diagnostic, with no weight change, "
                "no heldout construction and no full-document/deployment result.",
        "positions_per_document_max":8,"documents_per_domain_max":8,"seed":SEED}
    ROOT.mkdir(parents=True,exist_ok=True)
    study.seal(LOCK,contenders)
    return source


def anchors(teacher,student,qb,selected):
    text=selected["text"]
    byte=text.encode()
    q,qe=study.base.segment(text,lambda t:teacher.encode(t,add_special_tokens=False).ids,qb)
    s,se=study.base.segment(text,student.encode,student.physical_bytes)
    qcount={x:j+1 for j,x in enumerate(qe[:-1])}
    scount={x:j+1 for j,x in enumerate(se[:-1])}
    a=[]
    for end in sorted(qcount.keys()&scount.keys()):
        if end<8:
            continue
        try:
            prefix=byte[:end].decode()
        except UnicodeDecodeError:
            continue
        x,y=qcount[end],scount[end]
        if teacher.encode(prefix,add_special_tokens=False).ids==q[:x]and student.encode(prefix)==s[:y]:
            a.append({"byte":end,"q_target":x,"s_target":y})
    early=[x for x in a if x["byte"]<=128][:4]
    seen={x["byte"]for x in early}
    other=sorted((x for x in a if x["byte"]not in seen),
                 key=lambda x:sha256(f"oracle-anchor/{selected['id']}/{x['byte']}".encode()).digest())
    return selected|{"q":q,"s":s,"anchors":early+other[:8-len(early)]}


def grouped(logits,labels,n):
    order=np.argsort(labels,kind="stable")
    index=torch.tensor(order,device=logits.device)
    length=torch.tensor(np.bincount(labels,minlength=n),device=logits.device)
    y=logits.double().index_select(-1,index).T.contiguous()
    maximum=torch.segment_reduce(y,"max",lengths=length)
    factor=torch.repeat_interleave(maximum,length,dim=0,output_size=y.shape[0])
    return (maximum+torch.segment_reduce((y-factor).exp(),"sum",lengths=length).log()).T


@torch.inference_mode()
def run(gpu):
    p=freeze()
    qb,token_s,token_q=study.vocabulary(p)
    sg,qg,groups=study.grouping(qb,token_s)
    chosen={d:[anchors(token_q,token_s,qb,r)for r in sorted(rows,
        key=lambda q:sha256(f"oracle-same-prefix/{d}/{q['id']}".encode()).digest())[:8]]
        for d,rows in p["corpus"]["hold"].items()}
    study.seal(ROOT/"anchor_manifest.json",{"protocol_sha256":sha(LOCK),
        "anchors":{d:[{"id":r["id"],"anchors":r["anchors"]}for r in v]for d,v in chosen.items()}})
    device=f"cuda:{gpu}"
    values={}
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        pth=Path(p["teacher"]["path"])
        verify(pth/"model.safetensors",p["teacher"]["model_sha256"])
        teacher=load_checkpoint(pth,device)
        deploy=study.read(study.ROOT/"primary_release_receipt.json")["path"]
        student,_=deployment.load_primary_release(Path(deploy),device)
        fitted=student.get_output_embeddings()
        for domain,docs in chosen.items():
            values[domain]=[]
            for r in docs:
                if not r["anchors"]:
                    continue
                qid=[x["q_target"]for x in r["anchors"]]
                sid=[x["s_target"]for x in r["anchors"]]
                x=study.hidden(teacher,r["q"],151643,device)[qid]
                y=study.hidden(student,r["s"],0,device)[sid]
                teacher_z=grouped(teacher.lm_head(x),qg,len(groups)+1)[:,:len(groups)].log_softmax(-1)
                raw_logits=fitted.original(y)
                learned_logits=fitted.correct(raw_logits,y)
                base_z=grouped(raw_logits,sg,len(groups)).log_softmax(-1)
                learn_z=grouped(learned_logits,sg,len(groups)).log_softmax(-1)
                target=torch.tensor([r["s"][i]for i in sid],device=device)
                actual_group=torch.tensor(sg[target.cpu().numpy()].astype(np.int64),device=device)
                base_target=torch.nn.functional.cross_entropy(raw_logits.float(),target,reduction="none").double()
                qdelta=base_z.gather(1,actual_group[:,None])-teacher_z.gather(1,actual_group[:,None])
                learned_delta=base_z.gather(1,actual_group[:,None])-learn_z.gather(1,actual_group[:,None])
                for i,parent_anchor in enumerate(r["anchors"]):
                    values[domain].append(parent_anchor|{"id":r["id"],"teacher_oracle_minus_base_target_nll":float(qdelta[i]),
                        "learned_minus_base_target_nll":float(learned_delta[i]),"base_target_nll":float(base_target[i]),
                        "same_top_group":int(base_z[i].argmax())==int(teacher_z[i].argmax()),
                        "teacher_true_group_top":int(teacher_z[i].argmax())==int(actual_group[i]),
                        "base_true_group_top":int(base_z[i].argmax())==int(actual_group[i]),
                        "learned_true_group_top":int(learn_z[i].argmax())==int(actual_group[i])})
    study.seal(ROOT/"per_anchor.json",{"protocol_sha256":sha(LOCK),"docs":values})
    rng=np.random.default_rng(SEED)
    report={}
    for d,rows in values.items():
        domains={}
        for scope in ("all","early"):
            subset=[r for r in rows if scope=="all"or r["byte"]<=128]
            ids=sorted({r["id"]for r in subset})
            if not ids:
                domains[scope]={"documents":0,"positions":0}
                continue
            by_id=[[r for r in subset if r["id"]==i]for i in ids]
            counts=np.array([len(q)for q in by_id])
            batch=rng.integers(0,len(ids),size=(10000,len(ids)))
            stats={}
            for k in ("teacher_oracle_minus_base_target_nll","learned_minus_base_target_nll"):
                x=np.array([sum(r[k]for r in q)for q in by_id])
                stats[k]={"nat_per_target":float(x.sum()/counts.sum()),"ci95":np.quantile(
                    x[batch].sum(1)/counts[batch].sum(1),[.025,.975]).tolist()}
            domains[scope]={"documents":len(ids),"positions":len(subset),"paired":stats,
                "base_true_group_top":sum(r["base_true_group_top"]for r in subset),
                "teacher_true_group_top":sum(r["teacher_true_group_top"]for r in subset),
                "learned_true_group_top":sum(r["learned_true_group_top"]for r in subset),
                "teacher_and_base_same_top":sum(r["same_top_group"]for r in subset)}
        report[d]=domains
    study.seal(ROOT/"diagnostic.json",{"protocol_sha256":sha(LOCK),"per_anchor_sha256":sha(ROOT/"per_anchor.json"),
                                     "diagnostic_only":True,"scope":report})
    print("teacher group mass oracle",sha(ROOT/"diagnostic.json"),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--gpu",type=int,default=5)
    args=a.parse_args()
    torch.set_num_threads(4)
    run(args.gpu)
