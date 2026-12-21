"""Use a fixed 16-axis physical head budget across ASCII word starts and continuations."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import log
from pathlib import Path
import re
import unicodedata

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_wordstart_anchored_tails as anchored
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

coverage, odds, transfer, base, mix = anchored.coverage, anchored.odds, anchored.transfer, anchored.base, anchored.mix
ROOT = anchored.ROOT / "dual_bucket_readout"
WORK = anchored.WORK / "dual_bucket_readout"
LOCK = ROOT / "protocol.json"
GROUPED, HASH, SHARED, ZERO = "dual_lexical", "dual_stratified", "both_shared_rank16", "both_zero"
ARMS = (GROUPED,HASH,SHARED,ZERO)
ROLES = ("teacher","native49k",ZERO,"same_state_prior",transfer.C4_FIT,SHARED,HASH,GROUPED)
PAIR = "paired_readout.safetensors"
MANIFEST = "dual_bucket.json"
V,D,RANK = odds.V, odds.paired.D, odds.RANK
FILES_C4 = (transfer.DATA/"compression_cross_domain/cache"/transfer.C4.filename,
            transfer.DATA/"query_frontier_confirmation/cache"/transfer.C4_SECOND.filename)
SALT = "qwen05-physical-dual-bucket-v1"


def support(path,role):
    exact,_,_=odds.parent.demux(path)
    codes=mix.lex.decode(path)
    word=np.flatnonzero(~exact)[codes<5]
    w=np.zeros(V,dtype=bool); w[word]=True
    labels=[]
    for form,i in base.read(path/"tokenizer.json")["model"]["vocab"].items():
        if exact[i] or w[i]:
            continue
        b=base.payload(form)
        if re.fullmatch(b"[A-Za-z](?:[A-Za-z'-]*[A-Za-z])?",b):
            labels.append(i)
    continuation=np.array(sorted(labels),dtype="<i8")
    vocabulary=np.sort(np.r_[word,continuation]).astype("<i8")
    if role in (GROUPED,HASH):
        ground=w[vocabulary]
        if role==HASH:
            head=np.full(V,-1,dtype=np.int64); head[~exact]=codes%5
            strata=defaultdict(list)
            for j,i in enumerate(vocabulary):
                strata[(head[i],i//16384)].append(j)
            mixed=np.zeros(len(vocabulary),dtype=bool)
            for group in strata.values():
                wanted=int(ground[group].sum())
                order=sorted(group,key=lambda x:sha256(f"{SALT}/hash/{vocabulary[x]}".encode()).digest())
                mixed[order[:wanted]]=True
            ground=mixed
        parts=(vocabulary[ground],vocabulary[~ground])
    else:
        parts=(vocabulary,)
    if any(not p.size for p in parts) or len(np.unique(vocabulary))!=len(vocabulary):
        raise ValueError("The two-bucket definition must cover the same disjoint tail row IDs")
    return parts


def support_sha(parts):
    return sha256(b"".join(len(a).to_bytes(4,"little")+a.tobytes() for a in parts)).hexdigest()


def freeze():
    if LOCK.exists():
        p=base.read(LOCK)
        for raw,d in p["source_sha256"].items():
            path=Path(raw)
            if sha(path)!=d and path.name=="protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path=path.with_name("nondeterministic_protocol.json")
            verify(path,d)
        return p
    old=anchored.freeze()
    history=sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    records=[r for f in history for r in mix.old.prior_rows(base.read(f))]
    records += [json.loads(l) for f in transfer.OLD_C4 for l in f.read_text().splitlines()]
    known_ids={r["id"] for r in records}
    seen=set()
    for row in records:
        seen.update(transfer.fingerprints(row["text"]))
    old_lines={mix.ascii_cal.selection_identity(l) for r in records for l in r["text"].splitlines() if len(l)>=48}
    hosts={r["canonical_host"] for r in records if r.get("canonical_host")}
    hosts.update(r["canonical_hostname"] for f in transfer.PROVENANCE for r in base.read(f))
    for folder,which,spec in (("compression_cross_domain","wiki_c4_validation",transfer.C4),
                              ("query_frontier_confirmation","wiki_c4_confirmation",transfer.C4_SECOND)):
        extra,_=transfer.previous_hosts(transfer.DATA/folder,which,spec)
        hosts.update(extra)
    host_count=len(hosts)
    _,_,_,_,qa,sa=base.vocabularies()
    special=qa.keys()|sa.keys()

    def fresh(text):
        return (len(text.encode())>=128 and text==unicodedata.normalize("NFC",text)
                and not any(t in text for t in special) and seen.isdisjoint(transfer.fingerprints(text)))

    docs={"c4":[]}
    for index,path in enumerate(FILES_C4):
        verify(path,(transfer.C4,transfer.C4_SECOND)[index].sha256)
        retained=0
        for _,i,host,raw,url in transfer.ranked_rows(path,f"{SALT}/{index}"):
            text=raw.encode()[:base.BYTE_CAP].decode(errors="ignore")
            if host in hosts or not fresh(text):
                continue
            docs["c4"].append({"id":f"official-c4-en-validation-{index:05d}/dual/{i}","canonical_host":host,
                               "text":text,"bytes":len(text.encode()),"url":url})
            seen.update(transfer.fingerprints(text))
            hosts.add(host)
            retained+=1
            if retained==96:
                break
        if retained!=96:
            raise ValueError("Cannot fix 96 fresh canonical hosts in each original official validation shard")
    for locale,n in (("ewt",48),("zh",24),("ar",24)):
        docs[locale]=[]
        key=lambda r:sha256(f"{SALT}/{locale}/{r['id']}".encode()).digest()
        for r in sorted(anchored.guard_rows(locale),key=key):
            text=r["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            if r["id"] in known_ids or not fresh(text):
                continue
            if locale in ("zh","ar") and any(mix.ascii_cal.selection_identity(l) in old_lines for l in text.splitlines() if len(l)>=48):
                continue
            docs[locale].append({"id":r["id"],"text":text,"bytes":len(text.encode())})
            seen.update(transfer.fingerprints(text))
            if len(docs[locale])==n:
                break
        if len(docs[locale])!=n:
            raise ValueError(f"Could not freeze exact fresh guard for {locale}")
    prior=Path(old["baseline_models"]["same_state_prior"]["path"])
    groups={role:support(prior,role) for role in ARMS}
    union=np.sort(np.concatenate(groups[GROUPED]))
    if any(not np.array_equal(np.sort(np.concatenate(axes)),union) for axes in groups.values()):
        raise ValueError("All region-aware physical candidates require identical token support")
    train=old["train_archived"]["fit_extended"][:8]
    sizes={role:[len(a) for a in axes] for role,axes in groups.items()}
    if sizes[GROUPED]!=sizes[HASH] or sum(len(r["native_ids"]) for r in train)!=4096:
        raise ValueError("Prelocked support capacity or actual fit budget drifted")
    source=(Path(__file__),Path(anchored.__file__),Path(odds.paired.__file__),Path(mix.lex.__file__),
            Path(transfer.scriptwise.__file__),*FILES_C4,odds.ENGLISH,anchored.ZH,anchored.AR,
            *history,*transfer.PROVENANCE,*transfer.OLD_C4)
    p={"docs":docs,"train":train,"prior_excluded_host_count":host_count,"prior_text_rows":len(records),
       "source_sha256":{str(f):sha(f) for f in source},"support_sizes":sizes,
       "partition_sha256":{a:support_sha(x) for a,x in groups.items()},"roles":ROLES,
       "baselines":old["baseline_models"],"same_state_byte_cap":old["baseline_models"]["same_state_prior"]["physical_weights_and_indices_bytes"],
       "design":"Physically replace the original two 896x16 BF16 readout factors without changing bytes. Correction support is all "
                "original ASCII wordstart plus previously uncovered compressed ASCII letter continuations with no leading space. "
                "Use actual 4096 archived C4 train states and same-state original teacher readout, gauge by exact ASCII mass. "
                "Use teacher observed mean ASCII-conditional exposure sqrt clipped .25..4 as response priorities. Each arm "
                "shares original base and 16 total physical factor axes with old half shrink and clip 2. Lexical arm splits "
                "factors across two buckets. Minimum 4 each then allocate remaining 8 to leading training-only singular "
                "energies weighted by teacher absolute bucket exposure. Random split matches counts per old physical rank "
                "bin and ID band, adopts candidate ranks exactly. Shared rank16 on the entire same support and same-byte zero "
                "are further controls. Derive all token masks from original byte surfaces. Baselines unchanged.",
       "criterion":"Primary C4 lexical-vs-same_state and lexical-vs-shared each require upper<=0. Lexical-vs-hash assesses "
                   "linguistic partition specifically. Closing native49k requires upper<=0. Guard EWT/zh/ar upper<=+.01 "
                   "versus the original same-state entity. No outcomes used for rank or formulation selection."}
    ROOT.mkdir(parents=True,exist_ok=True)
    base.seal(LOCK,p)
    print("Native dual bucket plan locked",sha(LOCK),sizes,{k:len(x) for k,x in docs.items()},flush=True)
    return base.read(LOCK)


def original_rows(model, ids):
    emb=model.get_input_embeddings()
    slot=emb.logical[ids]-mix.lex.EXACT
    out=torch.empty((ids.numel(),D),device=ids.device,dtype=torch.float64)
    for code,first,last in emb.bins:
        index=((slot>=first)&(slot<last)).nonzero().flatten()
        if not index.numel():
            continue
        native=slot[index]
        coef,basis=emb.factors(code)
        coarse=emb.weight[emb.parents[native]].double()*emb.scales[native,None].double()
        residual=coef[native-first].double() @ basis[:coef.size(1)].double()
        out.index_copy_(0,index,coarse+residual)
    if (slot<0).any():
        raise ValueError("Cannot remap an exact original row as a tail residual")
    return out


class BucketHead(nn.Module):
    def __init__(self,prior,head_state,head_words,derived,partitions,ranks):
        super().__init__()
        self.prior=prior
        self.state_analysis=nn.Parameter(head_state,requires_grad=False)
        self.word_readout=nn.Parameter(head_words,requires_grad=False)
        self.ranges=np.cumsum([0,*ranks]).tolist()
        member=torch.cat(partitions)
        eligible_pos=torch.full((V,),-1,dtype=torch.long,device=member.device)
        eligible_pos[prior.eligible]=torch.arange(len(prior.eligible),device=member.device)
        belonging=eligible_pos[member]
        if (belonging<0).any():
            raise ValueError("Readout group outside existing ASCII gauge")
        self.counts=[len(b) for b in partitions]
        self.register_buffer("positions_in_ascii",belonging,persistent=False)
        for i,proj in enumerate(derived):
            self.register_buffer(f"projected_{i}",proj,persistent=False)

    @property
    def weight(self):
        return self.prior.weight

    def forward(self,x):
        logits=self.prior(x)
        native=logits.index_select(-1,self.prior.eligible).float()
        h=F.linear(x,self.state_analysis.T)
        increments=[]
        for i,(low,high) in enumerate(zip(self.ranges[:-1],self.ranges[1:],strict=True)):
            increments.append(F.linear(h[...,low:high],getattr(self,f"projected_{i}")).float().clamp(-2.,2.))
        with_delta=native.index_add(-1,self.positions_in_ascii,torch.cat(increments,dim=-1))
        normalizer=torch.logsumexp(with_delta,-1)-torch.logsumexp(native,-1)
        return logits.index_copy_(-1,self.prior.eligible,(with_delta-normalizer[...,None]).bfloat16())


def load_bucket(path,device):
    path=Path(path)
    m=base.read(path/MANIFEST)
    for f,d in m["files"].items():
        verify(path/f,d)
    model=mix.lex.load_lexical(path,device)
    part=support(path,m["role"])
    saved=load_file(path/PAIR)
    A,B=[saved[key].to(device) for key in ("state_analysis","word_readout")]
    ranks=m["ranks"]
    if (A.shape!=B.shape or A.shape!=(D,RANK) or A.dtype!=torch.bfloat16 or B.dtype!=torch.bfloat16
            or support_sha(part)!=m["support_sha256"] or sum(ranks)!=RANK or len(ranks)!=len(part)):
        raise ValueError("Persisted mapping differs from the exact 16-dimensional actual BF16 capacity")
    ids=[torch.from_numpy(x).to(device) for x in part]
    axis=np.cumsum([0,*ranks]).tolist()
    weight=[(original_rows(model,p)@B[:,lo:hi].double()).bfloat16() for p,lo,hi in zip(ids,axis[:-1],axis[1:],strict=True)]
    model.set_output_embeddings(BucketHead(model.lm_head,A,B,weight,ids,ranks))
    if model.lm_head.weight is not model.get_input_embeddings().weight or sum(p.numel() for p in model.parameters())!=m["parameters"]:
        raise ValueError("Tied physical embedding or parameter count changed")
    return model.eval()


def calibrate(p,device):
    anchor=p["baselines"]["same_state_prior"]
    path=Path(anchor["path"])
    model=mix.lex.load_lexical(path,device)
    groups={r:support(path,r) for r in ARMS}
    U=torch.from_numpy(groups[SHARED][0]).to(device)
    W=original_rows(model,U)
    exact,_,_=odds.parent.demux(path)
    indexed=model.lm_head.eligible
    kept=indexed[torch.from_numpy(exact).to(device)[indexed]]
    teacher_path=Path(p["baselines"]["teacher"]["path"])/"model.safetensors"
    verify(teacher_path,p["baselines"]["teacher"]["model_sha256"])
    T=load_file(teacher_path)[base.EMBED].to(device)
    T_all,T_exact,T_u=T[indexed],T[kept],T[U]
    states=[]
    for row in p["train"]:
        x=torch.tensor([[151643,*row["native_ids"][:-1]]],device=device)
        states.append(model.model(x,use_cache=False).last_hidden_state[0])
    H=torch.cat(states)
    if H.shape!=(4096,D):
        raise ValueError("Physically measured native calibration budget changed")
    res=[]; exposure=[]
    for h in H.split(64):
        z=model.lm_head(h).float()
        gauge_student=torch.logsumexp(z.index_select(-1,kept),-1,keepdim=True)
        gauge_teacher=torch.logsumexp(F.linear(h,T_exact).float(),-1,keepdim=True)
        y=F.linear(h,T_u).float()
        z_u=z.index_select(-1,U)
        res.append(y-gauge_teacher-z_u+gauge_student)
        total=torch.logsumexp(F.linear(h,T_all).float(),-1,keepdim=True)
        exposure.append((y-total).exp().sum(0))
    R=torch.cat(res)
    prob=torch.stack(exposure).sum(0)/len(H)
    priority=(prob.sqrt()/prob.sqrt().mean()).clamp(.25,4).double()
    priority/=priority.mean()
    X=H.double()
    pre={}
    raw={}
    positions={}
    for role in (GROUPED,HASH,SHARED):
        raw[role]=[]
        pre[role]=[]
        positions[role]=[]
        for ids in groups[role]:
            ix=torch.searchsorted(U,torch.from_numpy(ids).to(device))
            reduced,stats=odds.paired.reduced_rank(X,W[ix],R[:,ix],priority[ix])
            positions[role].append(ix)
            raw[role].append(reduced)
            pre[role].append(stats|{"mean_teacher_ASCII_mass":float(prob[ix].sum()),"scope_tokens":len(ix)})
    energy=[]
    for k in range(4,13):
        rg=(k,RANK-k)
        value=sum(info["mean_teacher_ASCII_mass"]*sum(v*v for v in info["best_whitened_singular_values"][:n])
                  for info,n in zip(pre[GROUPED],rg,strict=True))
        energy.append((value,rg))
    best=max(energy,key=lambda v:v[0])[1]
    allocation={GROUPED:best,HASH:best,SHARED:(16,),ZERO:(16,)}
    matrices={}
    for role in (GROUPED,HASH,SHARED):
        parts=raw[role]
        K=zip(parts,allocation[role],strict=True)
        a,b=zip(*[(x[:,:n],y[:,:n]) for (x,y),n in K],strict=True)
        matrices[role]=(torch.cat(a,dim=1).cpu().contiguous(),torch.cat(b,dim=1).cpu().contiguous())
        for entry,(a,b),ix,n in zip(pre[role],parts,positions[role],allocation[role],strict=True):
            pred=(X@a[:,:n].double())@(W[ix]@b[:,:n].double()).T
            tgt=R[:,ix].double()
            entry["fitted_rank"]=n
            entry["true_weighted_RMSE_original"]=float((tgt.square()*priority[ix]).mean().sqrt())
            entry["true_weighted_RMSE_after_clipped_BF16_factors"]=float(((tgt-pred.clamp(-2.,2.)).square()*priority[ix]).mean().sqrt())
        print("Actual budget allocation and trained RMS",role,allocation[role],
              [(a["true_weighted_RMSE_original"],a["true_weighted_RMSE_after_clipped_BF16_factors"]) for a in pre[role]],flush=True)
    matrices[ZERO]=tuple(torch.zeros((D,RANK),dtype=torch.bfloat16) for _ in range(2))
    base.seal(ROOT/"calibration.json",{"protocol_sha256":sha(LOCK),"real_training_native_positions":len(H),
              "student_body_forwards":len(states),"teacher_body_forwards":0,"model_backwards":0,
              "weighted_spectral_criterion":energy,"physical_rank_allocation":allocation,
              "readout_RMSE_by_bucket":pre,"known_mean_teacher_ASCII_scope_mass":float(prob.sum())})
    return matrices,allocation


def build(p,device):
    r=ROOT/"construction.json"
    if r.exists():
        obj=base.read(r); verify(LOCK,obj["protocol_sha256"]); return obj["models"]
    fit,ranks=calibrate(p,device)
    source=p["baselines"]["same_state_prior"]
    prior=Path(source["path"])
    unchanged={f:h for f,h in source["files"].items() if f!=PAIR}
    out={}
    for label,(u,v) in fit.items():
        path=WORK/label
        path.mkdir(parents=True,exist_ok=True)
        for name,h in unchanged.items():
            if not (path/name).exists():
                (path/name).hardlink_to(prior/name)
            verify(path/name,h)
        save_file({"state_analysis":u,"word_readout":v},path/PAIR)
        stored=load_file(path/PAIR)
        if (path/PAIR).stat().st_size!=(prior/PAIR).stat().st_size or any(
            not torch.equal(stored[n].view(torch.int16),x.view(torch.int16))
            for n,x in (("state_analysis",u),("word_readout",v))
        ):
            raise ValueError("The byte-for-byte serialized factor budget or true BF16 values changed")
        num=source["physical_parameters"]
        size=source["physical_weights_and_indices_bytes"]-(prior/PAIR).stat().st_size+(path/PAIR).stat().st_size
        if size!=p["same_state_byte_cap"]:
            raise ValueError("Real total parameter bytes differ from original same-state")
        m={"role":label,"ranks":ranks[label],"support_sha256":p["partition_sha256"][label],
           "files":unchanged|{PAIR:sha(path/PAIR)},"parameters":num,"bytes":size}
        base.seal(path/MANIFEST,m)
        out[label]=m|{"manifest_sha256":sha(path/MANIFEST),"path":str(path)}
    base.seal(r,{"protocol_sha256":sha(LOCK),"calibration_sha256":sha(ROOT/"calibration.json"),"models":out})
    return out


def summarize(p,raw):
    rng=np.random.default_rng(20261231)
    verdict={}
    groups=("exact","wordstart","continuations","other")
    for domain,docs in p["docs"].items():
        ids=[d["id"] for d in docs]
        size=np.array([d["bytes"] for d in docs])
        image=rng.integers(0,len(ids),(10000,len(ids)))
        norm=log(2)*size[image].sum(1)
        sums={}; targets={}
        for model in ROLES:
            rows=raw[model][domain]
            if [d["id"] for d in rows]!=ids or [d["bytes"] for d in rows]!=size.tolist():
                raise ValueError("Raw UTF-8 document keys differ across true physical models")
            sums[model]=np.array([d["nll"] for d in rows])
            if model=="native49k":
                continue
            targets[model]={}
            for key,name in zip(transfer.scriptwise.TARGET_GROUPS,groups,strict=True):
                c=[d["same_id_target_groups"][key] for d in rows]
                targets[model][name]={"count":sum(a["count"] for a in c),"nll":sum(a["nll"] for a in c)}
        for name in groups:
            if len({r[name]["count"] for r in targets.values()})!=1:
                raise ValueError("Independent native common targets changed")
        paired={}
        for model in (GROUPED,HASH,SHARED):
            paired[model]={}
            for ref in ROLES:
                if ref==model:
                    continue
                d=sums[model]-sums[ref]
                paired[model][ref]={"delta_bpb":float(d.sum()/(log(2)*size.sum())),
                                    "ci95_bpb":np.quantile(d[image].sum(1)/norm,[.025,.975]).tolist()}
        verdict[domain]={"docs":len(ids),"same_native_target_groups":targets,"paired":paired,
                         "bpb":{k:float(x.sum()/(log(2)*size.sum())) for k,x in sums.items()}}
    base.seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"construction_sha256":sha(ROOT/"construction.json"),
              "per_document_sha256":sha(ROOT/"per_document.json"),"domains":verdict,
              "native_body_assessment_forwards":len(ROLES)*sum(len(q) for q in p["docs"].values())})
    print("Physical dual-bucket outcomes finalized",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(gpu):
    p=freeze()
    device=f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        models=p["baselines"]|build(p,device)
        docs=transfer.rate.encodings({"models":models,"docs":p["docs"]})
        stable=Path(models["same_state_prior"]["path"])
        A,B=support(stable,GROUPED)
        exact,_,_=odds.parent.demux(stable)
        labels=np.full(V,3,dtype=np.uint8)
        labels[exact],labels[A],labels[B]=0,1,2
        raw={}
        for role in ROLES:
            info=models[role]; path=Path(info["path"])
            if role in ARMS:
                verify(path/MANIFEST,info["manifest_sha256"])
                model=load_bucket(path,device)
            elif role==transfer.C4_FIT:
                verify(path/"wordstart_internal_mixing.json",info["manifest_sha256"])
                model=mix.load_head(path,device)
            elif role=="same_state_prior":
                verify(path/"paired_state_adapter.json",info["manifest_sha256"])
                model=odds.paired.load_adapter(path,device)
            else:
                verify(path/"model.safetensors",info["model_sha256"])
                model=load_checkpoint(path,device)
            mode="native49k" if role=="native49k" else "teacher"
            raw[role]=transfer.scriptwise.score(model,mode,docs,info.get("boundary_id",151643),labels,device)
            del model
            print("Scored actual physical dual-bucket model",role,flush=True)
        base.seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"native_arms":raw})
        summarize(p,raw)


@torch.inference_mode()
def probe(gpu):
    p=base.read(LOCK); r=base.read(ROOT/"construction.json")
    verify(LOCK,r["protocol_sha256"])
    records=[]
    device=f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        path=Path(r["models"][GROUPED]["path"])
        verify(path/MANIFEST,r["models"][GROUPED]["manifest_sha256"])
        model=load_bucket(path,device)
        same=load_bucket(Path(r["models"][ZERO]["path"]),device)
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        source=AutoTokenizer.from_pretrained(base.SOURCE,local_files_only=True)
        outside=torch.ones(V,dtype=torch.bool,device=device)
        outside[model.lm_head.prior.eligible]=False
        for locale,docs in p["docs"].items():
            text=docs[0]["text"][:128]
            x=tok(text,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
            assert x[0].tolist()==source(text,add_special_tokens=False).input_ids
            y=model(x,use_cache=True)
            z=same(x,use_cache=False)
            assert torch.equal(y.logits[...,outside],z.logits[...,outside])
            first=y.logits[:,-1].argmax(-1,keepdim=True)
            latest=model(first,past_key_values=y.past_key_values,use_cache=True)
            concat=model(torch.cat((x,first),1),use_cache=False).logits[:,-1,:]
            generated=model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=2,do_sample=False)[0,x.size(1):].tolist()
            expected=[int(first),int(latest.logits.argmax())]
            if not generated or generated!=expected[:len(generated)] or latest.logits.shape!=(1,1,V):
                raise ValueError("Normal native full-vocab cached generate failed")
            g=model.lm_head.prior.eligible
            records.append({"locale":locale,"native_input_ids":x[0].tolist(),"generated_ids":generated,
                            "outside_original_ASCII_bits_preserved":True,"cached_vs_full_top1":bool(latest.logits.argmax()==concat.argmax()),
                            "max_absolute_logit_delta_cached_vs_full":float((latest.logits[:,0].float()-concat.float()).abs().max()),
                            "ASCII_scope_max_log_mass_difference":float((torch.logsumexp(y.logits[...,g].float(),-1)-
                                                                         torch.logsumexp(z.logits[...,g].float(),-1)).abs().max())})
    base.seal(ROOT/"native_probe.json",{"construction_sha256":sha(ROOT/"construction.json"),"checks":records})
    print("Dual physical model independent reload",sha(ROOT/"native_probe.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","probe"))
    parser.add_argument("--gpu",type=int,default=5)
    a=parser.parse_args()
    torch.set_num_threads(6)
    {"freeze":freeze,"run":lambda:run(a.gpu),"probe":lambda:probe(a.gpu)}[a.stage]()
