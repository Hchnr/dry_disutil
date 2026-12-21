"""Distil Qwen next-byte-prefix mass into a fixed-budget Smol hybrid readout."""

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
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from scripts import eval_qwen05_arabic_capacity_exchange as parent
from scripts import eval_qwen05_han_bpe_row_exchange as han
from scripts import eval_qwen05_smollm2_tokenizer_mapping as base
from scripts import fit_qwen05_cross_tokenizer_group_bias as bias
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

ROOT=parent.REPORT/"aligned_conditional_readout"
WORK=parent.WORK/"aligned_conditional_readout"
LOCK=ROOT/"protocol.json"
SEED,RANK,ANCHORS,RIDGE=20261219,8,32,.01
N_FIT,N_HOLD=10,24
TRAIN={"zh":Path("data/opus100_body_exchange_train/en-zh.json"),
       "ar":Path("data/opus100_body_exchange_train/ar-en.json"),
       "c4":Path("data/compression_cross_domain/wiki_c4_validation.jsonl")}
HELD={"zh":Path("data/wmt24pp_vocab_eval/zh_CN.jsonl"),"ar":Path("data/wmt24pp_vocab_eval/ar_SA.jsonl"),
      "c4":Path("data/olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl")}
ROLES=("teacher","student","static_teacher","conditional_teacher","conditional_natural")
read,seal=base.read,base.seal


def arabic(char):
    return parent.depth.arabic(char) and unicodedata.category(char).startswith("L")


def cut(text,limit):
    return text.encode("utf-8")[:limit].decode("utf-8",errors="ignore")


def key(text):
    return han.audit.normalize(cut(text,128))


def prior_rows(data):
    if isinstance(data,dict):
        if isinstance(data.get("id"),str) and isinstance(data.get("text"),str):
            yield data
        else:
            for val in data.values():
                yield from prior_rows(val)
    elif isinstance(data,list):
        for val in data:
            yield from prior_rows(val)


def source_rows(path, domain, split, known_author):
    if split!="fit" or domain=="c4":
        return [json.loads(line)for line in path.read_text().splitlines()]
    authority=read(path.parent/"manifest.json")
    if authority["split"]!="train":
        raise ValueError("The Chinese and Arabic fit prompts must be from the OPUS author training split")
    verify(path,authority["sources"][path.stem]["sha256"])
    raw=read(path)["rows"]
    four=[]
    for starts in range(0,len(raw),4):
        section=raw[starts:starts+4]
        if any(row["row_idx"]in known_author[domain]for row in section):
            continue
        four.append({"id":f"opus100-author-train-{domain}-{section[0]['row_idx']}",
                     "text":"\n".join(row["row"]["translation"][domain]for row in section),
                     "author_row_ids":[r["row_idx"]for r in section]})
    return four


def freeze():
    if LOCK.exists():
        p=read(LOCK)
        for source,digest in p["sources"].items():
            verify(Path(source),digest)
        return p
    parent_plan=read(parent.LOCK)
    reference=read(parent.REPORT/"artifacts.json")
    verify(parent.LOCK,reference["protocol_sha256"])
    previous=[q for q in sorted(base.ROOT.rglob("protocol.json"))if ROOT not in q.parents]
    earlier=[r for path in previous for r in prior_rows(read(path))]
    existing={r["id"]for r in earlier}
    descriptions={key(r["text"])for r in earlier}
    prior_author={k:set()for k in ("zh","ar")}
    for row in earlier:
        listed=row.get("author_row_ids")
        if not listed or not row["id"].startswith("opus100"):
            continue
        if "-zh" in row["id"]or "zh-" in row["id"]:
            prior_author["zh"].update(listed)
        if "-ar" in row["id"]or "ar-" in row["id"]:
            prior_author["ar"].update(listed)
    _,_,_,_,qc,sc=base.vocabularies()
    literals=qc.keys()|sc.keys()
    collections={}
    for phase,source,n,limit in (("fit",TRAIN,N_FIT,512),("hold",HELD,N_HOLD,1536)):
        collections[phase]={}
        for domain,path in source.items():
            selected=[]
            order=sorted(source_rows(path,domain,phase,prior_author),
                         key=lambda q:sha256(f"aligned-prefix-v1/{phase}/{domain}/{q['id']}".encode()).digest())
            for r in order:
                text=cut(r["text"],limit)
                token=key(text)
                if r["id"]in existing or token in descriptions:
                    continue
                if (len(text.encode())<128 or unicodedata.normalize("NFC",text)!=text or any(c in text for c in literals)
                        or (domain=="zh"and sum(bias.han(c)for c in text)<20)or (domain=="ar"and sum(arabic(c)for c in text)<20)):
                    continue
                selected.append({"id":r["id"],"text":text,"bytes":len(text.encode()),"author_row_ids":r.get("author_row_ids")})
                descriptions.add(token)
                existing.add(r["id"])
                if len(selected)==n:
                    break
            if len(selected)!=n:
                raise ValueError(f"Cannot fill independent {phase}:{domain}, {len(selected)}/{n} admissible documents")
            collections[phase][domain]=selected
    source=(Path(__file__),Path(han.__file__),Path(parent.__file__),Path(base.__file__),
            Path("data/opus100_body_exchange_train/manifest.json"),Path("data/wmt24pp_vocab_eval/manifest.json"),
            Path("data/olmo3_reserved_c4_hosts/manifest.json"),parent.REPORT/"artifacts.json",
            base.SOURCE/"tokenizer.json",*previous,*TRAIN.values(),*HELD.values())
    p={"sources":{str(f):sha(f)for f in source},"corpus":collections,
       "student":reference["models"]["cross_ar"],"teacher":parent_plan["existing"]["teacher"],
       "max_shared_anchors_per_document":ANCHORS,"max_unique_prediction_positions":N_FIT*len(TRAIN)*ANCHORS,
       "max_total_teacher_plus_student_fit_predictive_logits":2*N_FIT*len(TRAIN)*ANCHORS,
       "rank":RANK,"ridge":RIDGE,"roles":ROLES,"seed":SEED,
       "history_policy":"Use only joint teacher/student UTF-8 character and token boundaries. Re-encode the literal "
                        "raw byte prefix under both native graphs to prove causal prefix identity. Take at most 32 "
                        "positions per document by fixed digest after reserving up to eight early positions (<128 bytes). "
                        "Never compare same token index in mismatched tokenizers.",
       "group_policy":"Use complete first-character groups for alpha Arabic initials shared by both vocabularies "
                      "and the first 64 singleton Han characters in Qwen native-ID priority that are visible on both. "
                      "All other lexical rows group by their first byte, and control/unused rows share one group. "
                      "The teacher softmax includes its full physical vocabulary; renormalize group probability "
                      "only when the corresponding group is impossible for the student table.",
       "fit":"On these exact byte prefixes, fit additive student group logit offsets. Fixed rank8 PCA features "
             "from the real student final RMS hidden state; fit fractional cross-entropy target half teacher group "
             "mass and half true next-token group. Controls use a static teacher intercept or the same rank8 hidden "
             "architecture fitted solely to natural next-token groups. Bound and ridge the low-dimensional coefficients, "
             "then store BF16. No language detector, logit calibration on heldout, teacher runtime or main-weight update.",
       "test":"Native BF16 identical full raw documents, plus independently re-tokenized first <=128-byte prefixes, "
              "all output positions scored and common unscored document boundary. A primary method must improve both "
              "Chinese and Arabic full BPB with paired 95% upper below zero, while C4 upper <=+0.02 BPB. "
              "The comparison to static/true-label controls is separately reported, no selection from heldout."}
    ROOT.mkdir(parents=True,exist_ok=True)
    seal(LOCK,p)
    print("aligned readout registered",sha(LOCK),{s:{d:len(v)for d,v in q.items()}for s,q in collections.items()},flush=True)
    return read(LOCK)


def vocabulary(p):
    qv=base.vocabularies()[2]
    qbytes={i:base.payload(surface)for surface,i in qv.items()}
    student=han.HanExchangeBPE(Path(p["student"]["path"]))
    return qbytes,student,Tokenizer.from_file(str(base.SOURCE/"tokenizer.json"))


def first_char(raw):
    if not raw or raw[0]<128:
        return None
    n=2 if raw[0]<224 else 3 if raw[0]<240 else 4
    try:
        z=raw[:n].decode()
    except UnicodeDecodeError:
        return None
    return z if len(z)==1 else None


def grouping(qbytes,student):
    sval=set(student.physical_bytes.values())
    han_priority=[]
    arabic_chars=set()
    for i,u in sorted(qbytes.items()):
        c=first_char(u)
        if c is None or u!=c.encode() or u not in sval:
            continue
        if bias.han(c)and len(han_priority)<64:
            han_priority.append(c)
        if arabic(c):
            arabic_chars.add(c)
    fine=set(han_priority)|arabic_chars
    def group(raw):
        if raw is None:
            return "control"
        lead=first_char(raw)
        if lead in fine:
            return f"char:{lead}"
        return f"byte:{raw[0]:02x}"
    codes_s=[group(student.physical_bytes.get(i))for i in range(base.SIZE)]
    names=sorted(set(codes_s))
    idx={s:i for i,s in enumerate(names)}
    s=np.array([idx[x]for x in codes_s],dtype=np.uint16)
    q=np.array([idx.get(group(qbytes.get(i)),len(names))for i in range(151936)],dtype=np.uint16)
    seal(ROOT/"groups.json",{"plan_sha256":sha(LOCK),"group_names":names,"han_singletons":han_priority,
         "arabic_singletons":sorted(arabic_chars),"student_rows_per_bin":np.bincount(s).tolist(),
         "teacher_rows_per_bin_plus_unmatched":np.bincount(q,minlength=len(names)+1).tolist()})
    return s,q,names


def encoders(p,byte_q,student,teacher):
    rows={}
    for phase,corpora in p["corpus"].items():
        rows[phase]={}
        for domain,docs in corpora.items():
            rows[phase][domain]=[]
            for r in docs:
                text=r["text"]
                q,qedges=base.segment(text,lambda t:teacher.encode(t,add_special_tokens=False).ids,byte_q)
                s,sedges=base.segment(text,student.encode,student.physical_bytes)
                if phase=="fit":
                    b0=text.encode()
                    common=sorted(set(qedges[:-1])&set(sedges[:-1]))
                    qi={j:i+1 for i,j in enumerate(qedges)}
                    si={j:i+1 for i,j in enumerate(sedges)}
                    ok=[]
                    for end in common:
                        if end<8:
                            continue
                        try:
                            prefix=b0[:end].decode()
                        except UnicodeDecodeError:
                            continue
                        a,b=qi[end],si[end]
                        if teacher.encode(prefix,add_special_tokens=False).ids==q[:a]and student.encode(prefix)==s[:b]:
                            ok.append({"prefix_bytes":end,"teacher_target_index":a,"student_target_index":b})
                    early=[a for a in ok if a["prefix_bytes"]<=128][:8]
                    marks={z["prefix_bytes"]for z in early}
                    rest=sorted((a for a in ok if a["prefix_bytes"]not in marks),
                                key=lambda a:sha256(f"aligned-byte-anchors-v1/{r['id']}/{a['prefix_bytes']}".encode()).digest())
                    chosen=sorted(early+rest[:ANCHORS-len(early)],key=lambda a:a["prefix_bytes"])
                    if not chosen:
                        raise ValueError("Frozen fit document has no same-prefix causal witness")
                    rows[phase][domain].append(r|{"q":q,"s":s,"indices":chosen})
                else:
                    short=cut(text,128)
                    qi,_=base.segment(short,lambda t:teacher.encode(t,add_special_tokens=False).ids,byte_q)
                    si,_=base.segment(short,student.encode,student.physical_bytes)
                    rows[phase][domain].append(r|{"q":q,"s":s,"early_q":qi,"early_s":si,"early_bytes":len(short.encode())})
    entries={d:{r["id"]:r["indices"]for r in docs}for d,docs in rows["fit"].items()}
    n=sum(len(q)for d in entries.values()for q in d.values())
    if n>p["max_unique_prediction_positions"]or n==0:
        raise ValueError("Alignment count outside frozen budget")
    seal(ROOT/"alignment.json",{"plan_sha256":sha(LOCK),"examples":entries,"unique_anchors":n,
         "teacher_and_student_predictive_positions":2*n,
         "per_domain":{d:sum(len(v)for v in ids.values())for d,ids in entries.items()}})
    print("common-prefix anchors",n,{k:sum(len(v)for v in g.values())for k,g in entries.items()},flush=True)
    return rows


def group_partition(logits,ordering,count):
    # Group rows by their precomputed byte-prefix keys, and accumulate the complete physical vocabulary.
    z=logits.float().index_select(-1,ordering).T.contiguous()
    maxima=torch.segment_reduce(z,"max",lengths=count)
    loc=torch.repeat_interleave(maxima,count,dim=0,output_size=z.shape[0])
    ratios=torch.exp(z-loc)
    return (torch.segment_reduce(ratios,"sum",lengths=count).log()+maxima).T


def hidden(model, ids, starter, device):
    x=torch.tensor([[starter,*ids[:-1]]],device=device)
    return model.model(x,use_cache=False).last_hidden_state[0]


def collect_fit(teacher,student,fit,sg,qg,names,device):
    h,qpart,spart,target,matched=[],[],[],[],[]
    weights=[]
    for domain,docs in fit.items():
        subset=[]
        for r in docs:
            qind=[x["teacher_target_index"]for x in r["indices"]]
            sind=[x["student_target_index"]for x in r["indices"]]
            qstates=hidden(teacher,r["q"],151643,device)[qind]
            sstates=hidden(student,r["s"],0,device)[sind]
            qlogits=teacher.lm_head(qstates)
            slogits=student.lm_head(sstates)
            qs=group_partition(qlogits,torch.tensor(np.argsort(qg,kind="stable"),device=device),
                               torch.tensor(np.bincount(qg,minlength=len(names)+1),device=device))
            ss=group_partition(slogits,torch.tensor(np.argsort(sg,kind="stable"),device=device),
                               torch.tensor(np.bincount(sg,minlength=len(names)),device=device))
            if (float((qs.logsumexp(-1)-qlogits.float().logsumexp(-1)).abs().max())>7e-6
                    or float((ss.logsumexp(-1)-slogits.float().logsumexp(-1)).abs().max())>7e-6):
                raise ValueError("Next-byte mass does not account for full-vocabulary BF16 logits")
            matched.extend((qs[:,:len(names)].logsumexp(-1)-qs.logsumexp(-1)).exp().cpu().tolist())
            qpart.append(qs[:,:len(names)].softmax(-1).double().cpu().numpy())
            spart.append(ss.double().cpu().numpy())
            h.append(sstates.cpu())
            target.extend(int(sg[r["s"][i]])for i in sind)
            subset.extend(sind)
        weights.extend([1/(len(fit)*len(subset))]*len(subset))
        print("aligned fitting logits",domain,len(subset),flush=True)
    return torch.cat(h),np.concatenate(qpart),np.concatenate(spart),np.array(target),np.array(weights),matched


def context_basis(h):
    x=h.double()
    _,_,axes=torch.linalg.svd(x-x.mean(0),full_matrices=False)
    basis=axes[:RANK].T.contiguous().bfloat16()
    scores=h.float()@basis.float()
    center=scores.mean(0).bfloat16()
    scale=scores.std(0,unbiased=False).clamp_min(.05).reciprocal().bfloat16()
    return basis,center,scale


def features(h,basis,center,scale):
    return ((h.float()@basis.float()-center.float())*scale.float()).clamp(-3,3)


def fit_head(X,Q,S,label,weights,gauge,distill):
    H,G=S.shape
    free=np.array([x for x in range(G)if x!=gauge])
    R=X.shape[1]
    natural=np.eye(G)[label]
    desired=(Q+natural)/2 if distill else natural
    def objective(f):
        W=np.zeros((R,G))
        W[:,free]=f.reshape(R,-1)
        scores=S+X@W
        z=logsumexp(scores,axis=-1)
        prob=np.exp(scores-z[:,None])
        loss=weights@(z-(desired*scores).sum(1))+RIDGE*np.square(f).sum()
        gradient=(X.T@((prob-desired)*weights[:,None]))[:,free].reshape(-1)+2*RIDGE*f
        return float(loss),gradient
    bounds=[(-1,1)]*len(free)+[(-.25,.25)]*((R-1)*len(free))
    initial=np.zeros(len(free)*R)
    opt=minimize(objective,initial,method="L-BFGS-B",jac=True,bounds=bounds,
                 options={"maxiter":400,"ftol":1e-11,"gtol":1e-7})
    if not opt.success:
        raise ValueError(opt.message)
    W=np.zeros((R,G))
    W[:,free]=opt.x.reshape(R,-1)
    frozen=torch.tensor(W,dtype=torch.bfloat16)
    return frozen,{"iterations":int(opt.nit),"initial_loss":objective(initial)[0],
                   "float_optimum":float(opt.fun),"max_absolute_BF16_offset":float(frozen.abs().max()),
                   "float_bounded_coefficients":int(np.isclose(np.abs(opt.x),[bound[1]for bound in bounds]).sum()),
                   "num_fitted_coefficients":int(opt.x.size),"num_physically_stored_BF16_coefficients":frozen.numel()}


class AlignedBytePrefixReadout(nn.Module):
    """Native tied head with a persisted, tiny, hidden-conditioned byte-group adjustment."""

    def __init__(self,original,groups,offsets,basis=None,center=None,scale=None):
        super().__init__()
        self.original=original
        self.register_buffer("group_ids",groups)
        self.register_buffer("offsets",offsets)
        self.register_buffer("basis",basis)
        self.register_buffer("center",center)
        self.register_buffer("scale",scale)

    @property
    def weight(self):
        return self.original.weight

    def correct(self,raw,h):
        if self.basis is None:
            logits=self.offsets[0].float()[self.group_ids]
        else:
            y=features(h,self.basis,self.center,self.scale)
            logits=(y@self.offsets[1:].float()+self.offsets[0].float())[...,self.group_ids]
        return raw.float()+logits

    def forward(self,hidden):
        return self.correct(self.original(hidden),hidden)


def export(p,sg,names,basis,center,scale,heads,counts,metadata):
    folder=WORK/"release"
    folder.mkdir(parents=True,exist_ok=True)
    source=Path(p["student"]["path"])
    for name,key in p["student"]["graphs_sha256"].items():
        verify(source/name,key)
    verify(source/"model.safetensors",p["student"]["model_sha256"])
    for name in ("config.json","generation_config.json","model.safetensors",*p["student"]["graphs_sha256"]):
        if not(folder/name).exists():
            shutil.copy2(source/name,folder/name)
        verify(folder/name,sha(source/name))
    tensors={"basis":basis,"center":center,"scale":scale}|heads
    state=folder/"prefix_readout.safetensors"
    if not state.exists():
        save_file(tensors,state)
    strict=load_file(state)
    if set(strict)!=set(tensors)or any(not torch.equal(strict[k].view(torch.int16),x.view(torch.int16))for k,x in tensors.items()):
        raise ValueError("Packed readout differs from its actual BF16 fit")
    lut=folder/"groups.u16"
    provision=sg.astype("<u2").tobytes()
    if not lut.exists():
        lut.write_bytes(provision)
    if lut.read_bytes()!=provision:
        raise ValueError("Physical vocabulary lookup drifted")
    info={"protocol_sha256":sha(LOCK),"student":p["student"],"group_count":len(names),
          "tensor_sha256":sha(state),"group_sha256":sha(lut),"baseline_parameters":p["student"]["parameters"],
          "deployment_group_id_bytes":lut.stat().st_size,"context_basis_center_scale_BF16_values":basis.numel()+center.numel()+scale.numel(),
          "primary_BF16_intercept_and_slope_values":heads["conditional_teacher"].numel(),
          "primary_derived_tensor_payload_bytes":2*(basis.numel()+center.numel()+scale.numel()+heads["conditional_teacher"].numel()),
          "fit_readout_statistics":metadata,"counts":counts}
    seal(folder/"readout.json",info)
    seal(ROOT/"deployment.json",info|{"path":str(folder)})
    return folder


def load_student(folder, device, selected=None):
    info=read(folder/"readout.json")
    for name,digest in info["student"]["graphs_sha256"].items():
        verify(folder/name,digest)
    verify(folder/"model.safetensors",info["student"]["model_sha256"])
    verify(folder/"prefix_readout.safetensors",info["tensor_sha256"])
    verify(folder/"groups.u16",info["group_sha256"])
    model=load_checkpoint(folder,device)
    e,o=model.get_input_embeddings(),model.get_output_embeddings()
    if e.weight is not o.weight or sum(p.numel()for p in model.parameters())!=info["baseline_parameters"]or e.weight.dtype!=torch.bfloat16:
        raise ValueError("Physical tied checkpoint differs after reading conditional readout sidecar")
    state=load_file(folder/"prefix_readout.safetensors",device=device)
    groups=torch.tensor(np.frombuffer((folder/"groups.u16").read_bytes(),dtype="<u2").astype(np.int64),device=device)
    heads={}
    for tag in ("static_teacher","conditional_teacher","conditional_natural"):
        args=()if tag=="static_teacher"else tuple(state[k]for k in ("basis","center","scale"))
        heads[tag]=AlignedBytePrefixReadout(o,groups,state[tag],*args).eval()
    if selected is not None:
        model.set_output_embeddings(heads[selected])
    return model,heads


def nlls(model,head,ids,starter,device):
    x=hidden(model,ids,starter,device)
    target=torch.tensor(ids,device=device)
    scores={k:0. for k in ("native",*head)}
    raw_head=model.get_output_embeddings()
    for h,y in zip(x.split(128),target.split(128),strict=True):
        raw=raw_head(h)
        scores["native"]+=float(F.cross_entropy(raw.float(),y,reduction="none").sum(dtype=torch.float64))
        for k,impl in head.items():
            z=impl.correct(raw,h)
            scores[k]+=float(F.cross_entropy(z,y,reduction="none").sum(dtype=torch.float64))
    return scores


def test(teacher,student,heads,docs,device):
    table={}
    for domain,rows in docs.items():
        table[domain]=[]
        for row in rows:
            data={"id":row["id"],"bytes":row["bytes"],"early_bytes":row["early_bytes"],"sections":{}}
            for phase in ("full","early"):
                q=row["q"if phase=="full"else "early_q"]
                s=row["s"if phase=="full"else "early_s"]
                a=nlls(teacher,{},q,151643,device)
                b=nlls(student,heads,s,0,device)
                data["sections"][phase]={"teacher":a["native"],"student":b.pop("native"),**b}
            table[domain].append(data)
        print("new independent conditional readout",domain,len(rows),flush=True)
    return table


def summarize(data,counts):
    rng=np.random.default_rng(SEED)
    results={}
    for d,rows in data.items():
        results[d]={}
        for v,k in (("full","bytes"),("early","early_bytes")):
            denom=np.array([q[k]for q in rows])
            x={r:np.array([q["sections"][v][r]for q in rows])for r in ROLES}
            draws=rng.integers(0,len(rows),size=(10000,len(rows)))
            def compare(a,b):
                value=x[a]-x[b]
                return {"delta_bpb":float(value.sum()/(log(2)*denom.sum())),
                        "ci95_bpb":np.quantile(value[draws].sum(1)/(log(2)*denom[draws].sum(1)),[.025,.975]).tolist()}
            results[d][v]={"bpb":{r:float(val.sum()/(log(2)*denom.sum()))for r,val in x.items()},
                "conditional_vs_original":compare("conditional_teacher","student"),
                "conditional_vs_same_natural":compare("conditional_teacher","conditional_natural"),
                "conditional_vs_static":compare("conditional_teacher","static_teacher"),
                "conditional_vs_full_teacher":compare("conditional_teacher","teacher")}
    seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"scores_sha256":sha(ROOT/"per_document.json"),
        "deployment_sha256":sha(ROOT/"deployment.json"),"metrics":results,"counts":counts,
        "passed":all(x["full"]["conditional_vs_original"]["ci95_bpb"][1] <(.02 if d=="c4"else 0)
                     for d,x in results.items())})
    print("aligned conditional readout final",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(gpu):
    p=freeze()
    qb,encoding,qt=vocabulary(p)
    sg,qg,names=grouping(qb,encoding)
    inputs=encoders(p,qb,encoding,qt)
    device=f"cuda:{gpu}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        for tag in ("student","teacher"):
            verify(Path(p[tag]["path"])/"model.safetensors",p[tag]["model_sha256"])
        teacher=load_checkpoint(Path(p["teacher"]["path"]),device)
        student=load_checkpoint(Path(p["student"]["path"]),device)
        track=sum(len(rows)for rows in inputs["fit"].values())
        H,Q,S,Y,weights,mass=collect_fit(teacher,student,inputs["fit"],sg,qg,names,device)
        basis,center,scale=context_basis(H)
        const=np.ones((len(H),1))
        X=np.concatenate((const,features(H,basis,center,scale).double().numpy()),axis=1)
        heads,metadata={},{}
        for tag,mat,distill in (("static_teacher",const,True),("conditional_teacher",X,True),
                                ("conditional_natural",X,False)):
            heads[tag],metadata[tag]=fit_head(mat,Q,S,Y,weights,names.index("byte:20"),distill)
        counts={"fit_docs":track,"fit_common_prefix_anchors":len(H),"fit_teacher_forward_calls":track,
                "fit_student_forward_calls":track,"teacher_fit_raw_input_positions":sum(len(r["q"])for g in inputs["fit"].values()for r in g),
                "student_fit_raw_input_positions":sum(len(r["s"])for g in inputs["fit"].values()for r in g),
                "teacher_group_mass_in_student_support":float(np.mean(mass)),
                "neural_backward_calls":0,"heldout_documents":sum(map(len,inputs["hold"].values())),
                "heldout_teacher_and_student_forward_calls":4*sum(map(len,inputs["hold"].values()))}
        folder=export(p,sg,names,basis,center,scale,heads,counts,metadata)
        del student
        student,deployed=load_student(folder,device)
        result=test(teacher,student,deployed,inputs["hold"],device)
        seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"docs":result})
        summarize(result,counts)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","run"))
    a.add_argument("--gpu",type=int,default=5)
    args=a.parse_args()
    torch.set_num_threads(6)
    freeze()if args.stage=="freeze"else run(args.gpu)
