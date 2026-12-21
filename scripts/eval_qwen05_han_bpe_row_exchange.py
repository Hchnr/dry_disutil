"""Exchange fixed-budget Smol rows for exact Qwen Han rows and isolate token boundaries."""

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

from drydistill.bpe_visibility import VisibleBPE
from scripts import audit_qwen05_cross_tokenizer_readout as audit
from scripts import eval_qwen05_smollm2_tokenizer_mapping as base
from scripts import fit_qwen05_cross_tokenizer_group_bias as calibration
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.verify_qwen05_smollm2_mapping_reload import load_visible_qwen

ROOT = base.ROOT / "han_row_exchange"
WORK = base.WORK / "han_row_exchange"
LOCK = ROOT / "protocol.json"
EXCHANGES = 4096
CORPORA = {"pg19": Path("data/pg19/wiki_pg19_validation.jsonl"),
           "c4": Path("data/compression_cross_domain/wiki_c4_validation.jsonl"),
           "opus_zh": base.CORPORA["zh"], "wmt_zh": Path("data/wmt24pp_vocab_eval/zh_CN.jsonl")}
ARMS = ("teacher", "visible", "smol_base", "direct_disabled", "direct_enabled", "composed_disabled", "composed_enabled")
read, seal = base.read, base.seal


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for path, digest in p["sources"].items():
            verify(Path(path), digest)
        return p
    original, audit_text, calibrated = [read(x) for x in (base.LOCK, audit.LOCK, calibration.LOCK)]
    prior_input = [r for q in (original["docs"], audit_text["docs"], calibrated["fit"], calibrated["holdout"]) for s in q.values() for r in s]
    prior_ids = {r["id"] for r in prior_input}
    short_key = lambda s: audit.normalize(s.encode("utf-8")[:128].decode("utf-8", errors="ignore"))
    used = {short_key(r["text"]) for r in prior_input}
    q, s, qv, sv, qa, sa = base.vocabularies()
    tokens = set(qa) | set(sa)
    docs, filter_counts = {}, {}
    for domain, path in CORPORA.items():
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        picked, why = [], Counter()
        for row in sorted(raw, key=lambda r: sha256(f"han-exchange-v1/{domain}/{r['id']}".encode()).digest()):
            text = row["text"].encode("utf-8")[:base.BYTE_CAP].decode("utf-8",errors="ignore")
            marker = short_key(text)
            if row["id"] in prior_ids or marker in used:
                why["already_used_id_or_prefix"] += 1
                continue
            if (len(text.encode("utf-8")) < 128 or unicodedata.normalize("NFC",text)!=text
                    or any(t in text for t in tokens) or (domain.endswith("_zh") and sum(calibration.han(x) for x in text)<20)):
                why["short_nfc_special_or_non_han"] += 1
                continue
            if len(picked)<24:
                picked.append({"id":row["id"],"text":text,"bytes":len(text.encode("utf-8"))})
                used.add(marker)
        if len(picked)!=24:
            raise ValueError(f"Fresh independently paired raw cohort {domain} has only {len(picked)} documents")
        docs[domain], filter_counts[domain] = picked, dict(why)
    origin = base.ROOT/"artifacts.json"
    assets = (Path(__file__),Path(base.__file__),Path(load_visible_qwen.__code__.co_filename),
              base.LOCK,audit.LOCK,calibration.LOCK,origin,
              base.SOURCE/"tokenizer.json",base.TARGET/"tokenizer.json",*CORPORA.values())
    p={"sources":{str(f):sha(f)for f in assets},"docs":docs,"excluded":filter_counts,"models":read(origin)["models"],
       "rows":base.SIZE,"exchanges":EXCHANGES,"arms":ARMS,"raw_text_max_bytes":base.BYTE_CAP,"calibration_texts":0,
       "exchange_rule":"Choose the lowest 4,096 original Qwen BPE IDs that decode entirely to ordinary Han ideographs, "
                       "are two or more UTF-8 bytes, and have no exact lexical Smol counterpart. Replace the highest "
                       "4,096 Smol native IDs among ASCII, multi-byte, non-added, non-exact lexical rows. All other "
                       "native coordinates and every original non-ASCII row are left unchanged. The promoted Rust "
                       "added-token graph owns only tokenization metadata. Its visible model IDs reuse exchange slots. "
                       "Deleted original rows remain in the original graph and split into visible descendants.",
       "candidate":"Direct takes the actual Qwen physical tied row. Composed averages original Smol mean-student rows "
                   "from normal Rust decomposition of each promoted spelling. Neither sees text samples in construction. "
                   "Use enabled/disabled added-token graphs with each exact same table to isolate introduced boundaries. "
                   "Disabled does not restore deleted rows and thus controls them with the same softmax support.",
       "gate":"Primary direct_enabled compared with unchanged mean: both Chinese corpora paired 95% upper BPB "
              "difference below zero, and both English corpora upper absolute BPB degradation at most +0.02. "
              "Same-graph direct minus composed and same-weight enabled minus disabled are diagnostic."}
    ROOT.mkdir(parents=True,exist_ok=True)
    seal(LOCK,p)
    print("han vocabulary exchange frozen",sha(LOCK),{k:len(v)for k,v in docs.items()},flush=True)
    return read(LOCK)


def exchange():
    q,s,qv,sv,qa,sa=base.vocabularies()
    qmap={base.payload(x) for x in qv}
    smap={base.payload(x) for x in sv if x not in sa}
    old_tok=Tokenizer.from_file(str(base.TARGET/"tokenizer.json"))
    new_tok=Tokenizer.from_file(str(base.TARGET/"tokenizer.json"))
    selected, removed=[],[]
    for tok,i in sorted(qv.items(),key=lambda row:row[1]):
        raw=base.payload(tok)
        if raw in smap:
            continue
        try:
            word=raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if word and all(calibration.han(ch) for ch in word):
            ks=old_tok.encode(word,add_special_tokens=False).ids
            if not ks or len(ks)<2:
                raise ValueError("Transferred source word unexpectedly has no multi-piece Smol decomposition")
            selected.append({"qwen_id":i,"text":word,"original_smol_ids":ks})
            if len(selected)==EXCHANGES:
                break
    for tok,i in sorted(sv.items(),key=lambda row:-row[1]):
        if tok in sa:
            continue
        raw=base.payload(tok)
        if len(raw)>1 and raw.isascii() and raw not in qmap:
            removed.append(i)
            if len(removed)==EXCHANGES:
                break
    if len(selected)!=EXCHANGES or len(removed)!=EXCHANGES:
        raise ValueError("Fixed number of eligible independent source/target rows missing")
    removed_set=set(removed)
    if not all(removed_set.isdisjoint(x["original_smol_ids"])for x in selected):
        raise ValueError("Composition uses a replacement which was meant to be a preserved original input")
    if new_tok.add_tokens([AddedToken(r["text"],single_word=False,normalized=False,lstrip=False,rstrip=False,special=False)
                           for r in selected])!=EXCHANGES:
        raise ValueError("Rust target literal Han overlay did not introduce the exact number of surface nodes")
    for proposal,r in zip(selected,sorted(removed),strict=True):
        proposal.update({"physical_id":r,"promoted_graph_id":new_tok.token_to_id(proposal["text"])})
    if {x["promoted_graph_id"]for x in selected}!=set(range(base.SIZE,base.SIZE+EXCHANGES)):
        raise ValueError("Rust appending produced noncontiguous virtual coordinates")
    return selected,new_tok


class HanExchangeBPE:
    """Read the two persisted Rust graphs and expose reused physical IDs to stock Qwen2."""

    def __init__(self,directory):
        data=read(directory/"row_exchange.json")
        self.metadata=data
        self.graphs={k:Tokenizer.from_file(str(directory/f"{k}_graph.json"))for k in ("original","promoted")}
        original=read(directory/"original_graph.json")
        removed={r["physical_id"]for r in data["replacement_rows"]}
        keep=sorted(set(range(base.SIZE))-removed)
        expanded=VisibleBPE(original,keep)
        self.remap={i:(i,)for i in keep}
        for i in removed:
            self.remap[i]=tuple(expanded.student_to_graph_ids[k]for k in expanded._expansions[i])
        self.remap.update({r["promoted_graph_id"]:(r["physical_id"],)for r in data["replacement_rows"]})
        self.physical_bytes={i:base.payload(tok)for tok,i in original["model"]["vocab"].items()
                             if tok not in {t["content"]for t in original["added_tokens"]} and i in self.remap}
        self.physical_bytes.update({r["physical_id"]:r["text"].encode("utf-8")for r in data["replacement_rows"]})

    def encode(self,text,enabled=True):
        g=self.graphs["promoted" if enabled else "original"]
        return [piece for i in g.encode(text,add_special_tokens=False).ids for piece in self.remap[i]]

    def decode(self,ids):
        return b"".join(self.physical_bytes[i]for i in ids).decode("utf-8")


def export(p,rows,overlay):
    parent=p["models"]["smol_mean"]
    mean_dir=Path(parent["path"])
    source=base.SOURCE/"model.safetensors"
    verify(source,p["models"]["qwen_teacher"]["model_sha256"])
    verify(mean_dir/"model.safetensors",parent["model_sha256"])
    original=load_file(mean_dir/"model.safetensors")
    donor=load_file(source)
    inout=original[base.EMBED]
    moved=torch.tensor([r["physical_id"]for r in rows])
    qids=torch.tensor([r["qwen_id"]for r in rows])
    native=donor[base.EMBED][qids]
    alternate=torch.stack([inout[r["original_smol_ids"]].float().mean(0)for r in rows]).bfloat16()
    remainder=torch.ones(base.SIZE,dtype=torch.bool)
    remainder[moved]=False
    reports={}
    for tag,values in (("direct",native),("composed",alternate)):
        folder=WORK/tag
        folder.mkdir(parents=True,exist_ok=True)
        target=folder/"model.safetensors"
        for name in ("config.json","generation_config.json"):
            shutil.copyfile(mean_dir/name,folder/name)
        shutil.copyfile(base.TARGET/"tokenizer.json",folder/"original_graph.json")
        overlay.save(str(folder/"promoted_graph.json"))
        seal(folder/"row_exchange.json",{"plan_sha256":sha(LOCK),"replacement_rows":rows,
                                          "model_rows":base.SIZE})
        expected=inout.clone()
        expected[moved]=values
        if not target.exists():
            save_file(original|{base.EMBED:expected},target,metadata={"format":"pt"})
        data=load_file(target)
        if (data.keys()!=original.keys() or int(sum(x.numel()for x in data.values()))!=parent["parameters"]
                or not torch.equal(data[base.EMBED][remainder].view(torch.int16),inout[remainder].view(torch.int16))
                or not torch.equal(data[base.EMBED][moved].view(torch.int16),values.view(torch.int16))
                or any(not torch.equal(data[k].view(torch.int16),original[k].view(torch.int16))for k in data if k!=base.EMBED)):
            raise ValueError("The replacement failed on-disk rest-of-table or body identity")
        reports[tag]={"path":str(folder),"model_sha256":sha(target),"parameters":parent["parameters"],
                      "bitwise_retained_tied_rows":int(remainder.sum()),"bitwise_unchanged_body_tensors":len(original)-1,
                      "vocab_size":base.SIZE,"boundary_id":parent["boundary_id"],
                      "row_exchange_sha256":sha(folder/"row_exchange.json"),
                      "original_graph_sha256":sha(folder/"original_graph.json"),"promoted_graph_sha256":sha(folder/"promoted_graph.json")}
        print("real exchange artifact",tag,reports[tag]["model_sha256"][:12],flush=True)
        del data
    seal(ROOT/"artifacts.json",{"plan_sha256":sha(LOCK),"students":reports,
         "added_utf8_han_length_counts":{str(k):v for k,v in sorted(Counter(len(r["text"])for r in rows).items())},
         "source_native_lexical_id_range":[min(r["qwen_id"]for r in rows),max(r["qwen_id"]for r in rows)],
         "removed_target_id_range":[int(moved.min()),int(moved.max())]})
    return reports


def tokenize_all(p,report):
    q,s,qv,sv,qa,sa=base.vocabularies()
    all_bytes_q={i:base.payload(w)for w,i in qv.items()}
    all_bytes_s={i:base.payload(w)for w,i in sv.items()if w not in sa}
    teacher=Tokenizer.from_file(str(base.SOURCE/"tokenizer.json"))
    smol=Tokenizer.from_file(str(Path(p["models"]["smol_mean"]["path"])/"tokenizer.json"))
    visible,orig=load_visible_qwen(Path(p["models"]["qwen_visible"]["path"]))
    vbytes={i:all_bytes_q[x]for i,x in enumerate(visible.student_to_graph_ids)if x in all_bytes_q}
    lifted=HanExchangeBPE(Path(report["direct"]["path"]))
    if report["composed"]["row_exchange_sha256"]!=report["direct"]["row_exchange_sha256"]:
        raise ValueError("Inherited and compositional candidates must have exactly the same tokenization")
    new_ids={r["physical_id"]for r in lifted.metadata["replacement_rows"]}
    docs,stats={},{}
    for domain,values in p["docs"].items():
        docs[domain],stats[domain]=[],[]
        for row in values:
            x=row["text"]
            a,_=base.segment(x,lambda t:teacher.encode(t,add_special_tokens=False).ids,all_bytes_q)
            b,_=base.segment(x,lambda t:smol.encode(t,add_special_tokens=False).ids,all_bytes_s)
            c,_=base.segment(x,lambda t:visible.encode(t,add_special_tokens=False).ids,vbytes)
            d,_=base.segment(x,lambda t:lifted.encode(t,False),lifted.physical_bytes)
            e,_=base.segment(x,lambda t:lifted.encode(t,True),lifted.physical_bytes)
            if any(i in new_ids for i in d) or len(e)>base.BYTE_CAP or lifted.decode(e)!=x:
                raise ValueError("Frozen exchange/disabled control must account for exactly the same raw UTF-8")
            if orig.encode(x,add_special_tokens=False).ids!=a:
                raise ValueError("The original graph receipt must reproduce the complete Qwen encoder")
            docs[domain].append({"id":row["id"],"bytes":row["bytes"],"teacher":a,"smol_base":b,"visible":c,
                "direct_disabled":d,"direct_enabled":e,"composed_disabled":d,"composed_enabled":e})
            stats[domain].append({"id":row["id"],"tokens_teacher":len(a),"tokens_smol":len(b),"tokens_visible":len(c),
                                  "tokens_disabled":len(d),"tokens_enabled":len(e),"promoted_targets":sum(i in new_ids for i in e),
                                  "bytes_from_promoted_tokens":sum(len(lifted.physical_bytes[i]) for i in e if i in new_ids)})
    seal(ROOT/"segmentation.json",{"protocol_sha256":sha(LOCK),"stats":stats})
    return docs


def statistics(values,p):
    rng=np.random.default_rng(20261219)
    metrics={}
    for domain,rows in p["docs"].items():
        order=[r["id"]for r in rows]
        bytes_=np.array([r["bytes"]for r in rows])
        ix=rng.integers(0,len(order),(10000,len(order)))
        losses={}
        for role in ARMS:
            raw=values[role][domain]
            if [r["id"]for r in raw]!=order or [r["bytes"]for r in raw]!=bytes_.tolist():
                raise ValueError("Natural document pairing broken")
            losses[role]=np.array([r["nll"]for r in raw])
        def delta(a,b):
            d=losses[a]-losses[b]
            return {"point":float(d.sum()/(log(2)*bytes_.sum())),
                    "ci95":np.quantile(d[ix].sum(1)/(log(2)*bytes_[ix].sum(1)),[.025,.975]).tolist()}
        metrics[domain]={"bpb":{r:float(x.sum()/(log(2)*bytes_.sum()))for r,x in losses.items()},
                         "direct_enabled_minus_baseline":delta("direct_enabled","smol_base"),
                         "direct_enabled_minus_visible":delta("direct_enabled","visible"),
                         "direct_enabled_minus_disabled":delta("direct_enabled","direct_disabled"),
                         "composed_enabled_minus_disabled":delta("composed_enabled","composed_disabled"),
                         "direct_minus_composed_enabled":delta("direct_enabled","composed_enabled"),
                         "direct_minus_composed_disabled":delta("direct_disabled","composed_disabled")}
    gate=all(m["direct_enabled_minus_baseline"]["ci95"][1]<(0 if domain.endswith("_zh")else .02)for domain,m in metrics.items())
    seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"raw_sha256":sha(ROOT/"per_document.json"),
                              "model_sha256":sha(ROOT/"artifacts.json"),"segmentation_sha256":sha(ROOT/"segmentation.json"),
                              "metrics":metrics,"passed":gate,"construction_texts":0,"construction_native_forwards":0,
                              "assessment_body_forwards":sum(len(v)for v in p["docs"].values())*len(ARMS),
                              "input_token_counts_including_unscored_boundary":{r:sum(q["tokens"] for v in values[r].values()for q in v) for r in ARMS}})
    print("han row exchange raw-byte result",sha(ROOT/"summary.json"),"pass",gate,flush=True)


def run(index):
    p=freeze()
    WORK.mkdir(parents=True,exist_ok=True)
    rows,token=exchange()
    reports=export(p,rows,token)
    inputs=tokenize_all(p,reports)
    device=f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        all_results={}
        for name,roles,asset in (
            ("teacher",("teacher",),p["models"]["qwen_teacher"]),
            ("visible",("visible",),p["models"]["qwen_visible"]),
            ("smol_base",("smol_base",),p["models"]["smol_mean"]),
            ("direct",("direct_disabled","direct_enabled"),reports["direct"]),
            ("composed",("composed_disabled","composed_enabled"),reports["composed"])):
            folder=Path(asset["path"])
            verify(folder/"model.safetensors",asset["model_sha256"])
            model=load_checkpoint(folder,device)
            weight=model.get_input_embeddings().weight
            if (weight is not model.get_output_embeddings().weight or weight.dtype!=torch.bfloat16
                    or sum(x.numel()for x in model.parameters())!=asset["parameters"]):
                raise ValueError("Wrong stock physical Qwen amount after the vocabulary exchange")
            for role in roles:
                all_results[role]=base.evaluate(model,inputs,asset["boundary_id"],role,device)
                print("scored true equal-byte model",role,flush=True)
            del model
            torch.cuda.empty_cache()
    seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"rows":all_results})
    statistics(all_results,p)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","run"))
    a.add_argument("--gpu",type=int,default=5)
    cfg=a.parse_args()
    torch.set_num_threads(4)
    freeze()if cfg.stage=="freeze"else run(cfg.gpu)
