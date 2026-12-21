"""Replace sparse row enumeration with full-coverage signed 4-bit readout assignments."""

import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path
import unicodedata

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_sparse_row_capacity as sparse
from scripts.ifeval_run import sha, verify
from scripts.compression_nll import load_checkpoint

dual,base,transfer,odds,mix=sparse.dual,sparse.base,sparse.transfer,sparse.odds,sparse.mix
ROOT=sparse.ROOT/"broad_tail_codebook"
WORK=sparse.WORK/"broad_tail_codebook"
LOCK=ROOT/"protocol.json"
CAUSAL,STATIC,HASH,ZERO="causal_nibble","static_nibble","permuted_nibble","zero_nibble"
ARMS=(CAUSAL,STATIC,HASH,ZERO)
ROLES=("teacher","native49k","same_state_prior",transfer.C4_FIT,*ARMS)
D,V,R=dual.D,dual.V,dual.RANK
SIDE,MANIFEST="broad_tail.safetensors","broad_tail.json"
ZH=mix.C/"zh_gsd-ud-train.conllu"
ZH_SHA="de36e605a4786edb00097165cfc0ee425ab668a2dfc1da7ce4652ba4d2585b1e"
SALT="qwen05-broad-tail-balanced-code-v1"


def held_docs(records):
    used={r["id"] for r in records}
    known=set()
    for q in records:
        known.update(transfer.fingerprints(q["text"]))
    articles={k.rsplit("/",1)[0] for k in used if k.startswith("UD-Arabic-PADT/")}
    old_lines={mix.ascii_cal.selection_identity(l) for r in records for l in r["text"].splitlines() if len(l)>=48}
    hosts={r["canonical_host"] for r in records if r.get("canonical_host")}
    hosts.update(r["canonical_hostname"] for f in transfer.PROVENANCE for r in base.read(f))
    for folder,key,src in (("compression_cross_domain","wiki_c4_validation",transfer.C4),
                            ("query_frontier_confirmation","wiki_c4_confirmation",transfer.C4_SECOND)):
        h,_=transfer.previous_hosts(transfer.DATA/folder,key,src)
        hosts.update(h)
    previous_host_count=len(hosts)
    _,_,_,_,qa,sa=base.vocabularies()
    special=qa.keys()|sa.keys()

    def usable(t):
        return len(t.encode())>=128 and t==unicodedata.normalize("NFC",t) and not any(s in t for s in special) and known.isdisjoint(transfer.fingerprints(t))

    docs={"c4":[]}
    for i,f in enumerate(dual.FILES_C4):
        verify(f,(transfer.C4,transfer.C4_SECOND)[i].sha256)
        n=0
        for _,row,host,raw,url in transfer.ranked_rows(f,f"{SALT}/{i}"):
            text=raw.encode()[:base.BYTE_CAP].decode(errors="ignore")
            if host in hosts or not usable(text):
                continue
            docs["c4"].append({"id":f"official-c4-en-validation-{i:05d}/broad/{row}","text":text,"bytes":len(text.encode()),"url":url,"canonical_host":host})
            hosts.add(host); known.update(transfer.fingerprints(text)); n+=1
            if n==96: break
        if n!=96:
            raise ValueError("Require 96 genuinely unused C4 validation hosts per source shard")
    verify(ZH,ZH_SHA)
    zh=[l.removeprefix("# text = ") for l in ZH.read_text().splitlines() if l.startswith("# text = ")]
    new_zh=[{"id":f"UD-Chinese-GSD/r2.17/train/{i:05d}","text":"\n".join(zh[i:i+6])}
            for i in range(0,len(zh)-5,6)]
    for d,n,pool in (("ewt",48,dual.anchored.guard_rows("ewt")),("zh",24,new_zh),("ar",24,dual.anchored.guard_rows("ar"))):
        docs[d]=[]
        key=lambda r:sha256(f"{SALT}/{d}/{r['id']}".encode()).digest()
        for raw in sorted(pool,key=key):
            ident=raw["id"]
            article=ident.rsplit("/",1)[0]
            text=raw["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            if ident in used or (d=="ar" and article in articles) or not usable(text):
                continue
            if d in ("zh","ar") and any(mix.ascii_cal.selection_identity(l) in old_lines for l in text.splitlines() if len(l)>=48):
                continue
            docs[d].append({"id":ident,"text":text,"bytes":len(text.encode())})
            known.update(transfer.fingerprints(text))
            if d=="ar": articles.add(article)
            if len(docs[d])==n: break
        if len(docs[d])!=n:
            raise ValueError(f"Couldn't freeze genuinely new {d} guard documents")
    return docs,previous_host_count


def freeze():
    if LOCK.exists():
        p=base.read(LOCK)
        for name,d in p["sources"].items():
            path=Path(name)
            if sha(path)!=d and path.name=="protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path=path.with_name("nondeterministic_protocol.json")
            verify(path,d)
        return p
    old=sparse.freeze()
    construction=base.read(sparse.ROOT/"construction.json")
    verify(sparse.LOCK,construction["protocol_sha256"])
    history=sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    records=[r for f in history for r in mix.old.prior_rows(base.read(f))]
    records += [json.loads(l) for f in transfer.OLD_C4 for l in f.read_text().splitlines()]
    docs,hosts=held_docs(records)
    prior=Path(old["existing_models"]["same_state_prior"]["path"])
    support=dual.support(prior,dual.GROUPED)
    physical=construction["models"][sparse.ZERO]
    quant_file=Path(physical["path"])/sparse.SIDE
    verify(quant_file,physical["files"][sparse.SIDE])
    p={"docs":docs,"train":old["train"],"roles":ROLES,"models":old["existing_models"],
       "physical_budget":old["baseline_budget_weights_and_indices"],"source_int8_file":str(quant_file),
       "source_int8_sha256":sha(quant_file),"scope_sha256":dual.support_sha(support),
       "scope_sizes":[len(s) for s in support],"historical_hosts":hosts,"historical_texts":len(records),
       "sources":{str(f):sha(f) for f in (Path(__file__),Path(sparse.__file__),Path(dual.__file__),Path(odds.paired.__file__),
                   Path(transfer.scriptwise.__file__),sparse.ROOT/"construction.json",quant_file,ZH,dual.anchored.AR,
                   odds.ENGLISH,*dual.FILES_C4,*history,*transfer.PROVENANCE,*transfer.OLD_C4)},
       "method":"Retain identical archived int8 prior. Fit two tiny BF16 codebooks from teacher-original shared row residuals "
                "in the same 32 decoded directions, weighted by a half identity half normalized native C4-state metric. "
                "Seven deterministic Lloyd prototypes per lexical arm with an equal blend of uniform and capped sqrt teacher "
                "exposure; code0 zero, 1:8 +half prototype, 8:15 -half same, 15 half mean. Actual 51338 row IDs are implicit in "
                "original byte/rank rule, each 4 bits. Old held data do not select weights. Fit only 8192 registered C4 native TRAIN "
                "positions. Static geometry selects true whitened row delta. Causal code maximizes exact matched teacher-softmax "
                "first-order direction minus diagonal quadratic, plus .025 geometric gain. Objective targets .75 teacher conditional "
                "weighted by teacher selected mass and .25 true observed continuation, no activation backprop. Preserve the old "
                "combined ASCII-tail scope mass and leave all unsupported columns BF16 exact. Permuted control preserves native ID "
                "band and exposure-quartile code frequencies. Physical all-zero is true same format and bytes.",
       "guard":"C4 paired upper <=0 vs same byte zero, static and permuted indicates mechanism, vs incumbent BF16 indicates frontier. "
               "49k closure separately <=0. EWT, zh/ar guard <=+.01 versus original BF16. No inference mixing or holdout adaptation."}
    ROOT.mkdir(parents=True,exist_ok=True)
    base.seal(LOCK,p)
    print("Joined physical nibble support fixed",sha(LOCK),p["scope_sizes"],{k:len(v) for k,v in docs.items()},flush=True)
    return base.read(LOCK)


def pack(codes):
    if codes.numel()%2 or codes.min()<0 or codes.max()>15:
        raise ValueError("An exact implicit two-nibble layout is required")
    b=codes.to(torch.uint8).reshape(-1,2)
    return (b[:,0] | (b[:,1]<<4)).contiguous()


def unpack(blob):
    return torch.stack((blob&15,blob>>4),dim=-1).flatten().long()


def reconstruct_read(model,stored,scope):
    A,W,P,dict_=sparse.decoded(model,stored)
    prototypes=(stored["centers"].reshape(32,2*R).float()@dict_.T).bfloat16()
    wire=unpack(stored["rows"])
    if len(wire)!=sum(len(x) for x in scope):
        raise ValueError("Implicit stable full vocabulary packed map changed")
    old_eligible=model.lm_head.eligible
    inv=torch.full((V,),-1,dtype=torch.long,device=A.device)
    inv[old_eligible]=torch.arange(len(old_eligible),device=A.device)
    target=torch.from_numpy(np.concatenate(scope)).to(A.device)
    if (inv[target]<0).any():
        raise ValueError("New codes escaped fixed ASCII partition")
    code=wire.clone()
    code[len(scope[0]):]+=16
    return A,inv[W],P,target,code,prototypes


class BroadHead(nn.Module):
    def __init__(self,prior,physical,vectors):
        super().__init__()
        self.prior=prior
        for n,x in physical.items():
            if n!="rows":
                self.register_parameter(n,nn.Parameter(x,requires_grad=False))
        for name,value in zip(("A","wloc","proj","target","code","weights"),vectors,strict=True):
            self.register_buffer(name,value,persistent=False)
    @property
    def weight(self):
        return self.prior.weight
    def forward(self,h):
        z=self.prior(h)
        before=z.index_select(-1,self.prior.eligible).float()
        old=before.index_add(-1,self.wloc,F.linear(F.linear(h,self.A.T),self.proj).float().clamp(-2.,2.))
        old=old-(torch.logsumexp(old,-1)-torch.logsumexp(before,-1))[...,None]
        z.index_copy_(-1,self.prior.eligible,old.bfloat16())
        rows=z.index_select(-1,self.target).float()
        score=F.linear(h,self.weights).index_select(-1,self.code).float()
        u=rows+score
        u=u-(torch.logsumexp(u,-1)-torch.logsumexp(rows,-1))[...,None]
        return z.index_copy_(-1,self.target,u.bfloat16())


def load_model(path,device):
    path=Path(path)
    m=base.read(path/MANIFEST)
    for n,d in m["files"].items(): verify(path/n,d)
    physical=load_file(path/SIDE,device=device)
    if physical["rows"].dtype!=torch.uint8 or physical["centers"].shape!=(2,16,2*R) or physical["centers"].dtype!=torch.bfloat16:
        raise ValueError("Physically persisted Qwen codebook or row assignments are invalid")
    model=mix.lex.load_lexical(path,device)
    model._sparse_source=str(path)
    support=dual.support(path,dual.GROUPED)
    if dual.support_sha(support)!=m["support_sha256"]:
        raise ValueError("Portable full-ID codebook namespace changed")
    model.set_output_embeddings(BroadHead(model.lm_head,physical,reconstruct_read(model,physical,support)))
    if model.lm_head.weight is not model.get_input_embeddings().weight or sum(p.numel() for p in model.parameters())!=m["parameters"]:
        raise ValueError("The newly materialized integer codes changed shared physical input topology")
    return model.eval()


def learn_centers(x,metric,exposure):
    weights=(exposure.sqrt()/exposure.sqrt().mean()).clamp(.25,4).mul(.5).add(.5)
    factor=torch.linalg.cholesky(metric)
    z=x@factor
    distance=z.square().sum(-1)
    centers=[]
    for _ in range(7):
        k=(distance*weights).argmax()
        centers.append(x[k])
        distance=(z-z[k]).square().sum(-1).minimum(distance)
    centers=torch.stack(centers)
    for _ in range(8):
        c=centers@factor
        dis=z.square().sum(-1,keepdim=True)-2*z@c.T+c.square().sum(-1)
        idx=dis.argmin(-1)
        denom=torch.zeros(7,device=x.device,dtype=x.dtype).index_add_(0,idx,weights)
        totals=torch.zeros_like(centers).index_add_(0,idx,x*weights[:,None])
        centers=torch.where((denom>0)[:,None],totals/denom.clamp_min(1e-10)[:,None],centers)
    mean=((weights[:,None]*x).sum(0)/weights.sum())[None,:]
    return torch.cat((torch.zeros_like(mean),.5*centers,-.5*centers,.5*mean),dim=0).bfloat16()


def shuffled(code,groups,exposure):
    out=code.clone()
    offset=0
    for ids in groups:
        size=len(ids)
        e=exposure[offset:offset+size].cpu().numpy()
        q=np.quantile(e,[.25,.5,.75])
        a=np.searchsorted(q,e,side="right")
        bins=ids//32768
        for band in set(bins.tolist()):
            for level in range(4):
                sub=np.flatnonzero((bins==band)&(a==level)).tolist()
                if not sub:continue
                order=sorted(sub,key=lambda i:sha256(f"{SALT}/permutation/{ids[i]}".encode()).digest())
                old=code[offset+np.roll(order,len(order)//2)]
                out[offset+np.array(order)]=old
        offset+=size
    return out


def fit(p,device):
    prior=Path(p["models"]["same_state_prior"]["path"])
    model=mix.lex.load_lexical(prior,device)
    model._sparse_source=str(prior)
    head=model.lm_head
    q=load_file(p["source_int8_file"],device=device)
    physical={k:q[k] for k in ("state_q","state_scale","word_q","word_scale")}
    A,words,projection,dict_=sparse.decoded(model,physical)
    groups=dual.support(prior,dual.GROUPED)
    U=torch.from_numpy(np.concatenate(groups)).to(device)
    limits=np.cumsum([0,*map(len,groups)]).tolist()
    if dual.support_sha(groups)!=p["scope_sha256"]:
        raise ValueError("Original declared broad vocabulary geometry differs")
    target_map=torch.full((V,),-1,dtype=torch.long,device=device)
    target_map[U]=torch.arange(len(U),device=device)
    H=[]; targets=[]
    for row in p["train"]:
        x=torch.tensor([[151643,*row["native_ids"][:-1]]],device=device)
        H.append(model.model(x,use_cache=False).last_hidden_state[0])
        targets.extend(row["native_ids"])
    H=torch.cat(H)
    y=target_map[torch.tensor(targets,device=device)]
    if H.shape!=(8192,D):
        raise ValueError("Native body must use exactly archived 8192 train positions")
    teacher_src=Path(p["models"]["teacher"]["path"])/"model.safetensors"
    verify(teacher_src,p["models"]["teacher"]["model_sha256"])
    weight=load_file(teacher_src)[base.EMBED].to(device)
    T_u,T_a=weight[U],weight[head.eligible]
    B=dict_.double()
    X=H.double()
    cov=X.T@X/len(X)
    covariance=.5*cov/cov.diagonal().mean()+.5*torch.eye(D,dtype=torch.float64,device=device)
    metric=B.T@covariance@B
    metric.diagonal().add_(.001*metric.diagonal().mean())
    true=dual.original_rows(model,U)
    row=torch.cholesky_solve(((T_u.double()-true)@covariance@B).T.contiguous(),torch.linalg.cholesky(metric)).T
    exp=torch.zeros(len(U),device=device,dtype=torch.float64)
    for h in H.split(64):
        host=F.linear(h,T_u).float()
        denom=torch.logsumexp(F.linear(h,T_a).float(),-1,keepdim=True)
        exp+=(host-denom).exp().sum(0).double()
    centers=torch.stack([learn_centers(row[lo:hi],metric,exp[lo:hi]) for lo,hi in zip(limits[:-1],limits[1:],strict=True)])
    W=(centers.float()@dict_.T).bfloat16()
    geo=[]; linear=[]; diag=[]
    for k,(lo,hi) in enumerate(zip(limits[:-1],limits[1:],strict=True)):
        P=centers[k].double()
        geo.append((row[lo:hi]@metric@P.T-.5*(P@metric*P).sum(-1)).float())
        linear.append(torch.zeros_like(geo[-1]))
        diag.append(torch.zeros_like(geo[-1]))
    before_loss=0.
    for h,actual in zip(H.split(64),y.split(64),strict=True):
        z=sparse.shift_output(head,A,words,projection,h).index_select(-1,U).float()
        q=F.linear(h,T_u).float()
        a=F.linear(h,T_a).float()
        mass=(torch.logsumexp(q,-1)-torch.logsumexp(a,-1)).exp()
        teacher=(.75*mass[:,None])*q.softmax(-1)
        hits=actual>=0
        total=.75*mass+.25*hits
        ps=z.softmax(-1)
        truth=teacher-total[:,None]*ps
        if hits.any(): truth[hits,actual[hits]]+=.25
        variance=total[:,None]*ps*(1-ps)
        before_loss+=float((torch.logsumexp(z,-1)*total-(z*teacher).sum(-1)).sum()-.25*z[hits,actual[hits]].sum())
        for g,(lo,hi) in enumerate(zip(limits[:-1],limits[1:],strict=True)):
            options=F.linear(h,W[g]).float()
            linear[g]+=truth[:,lo:hi].T@options
            diag[g]+=variance[:,lo:hi].T@options.square()
    objective=[l-.5*d+.025*g for l,d,g in zip(linear,diag,geo,strict=True)]
    C=torch.cat([x.argmax(-1) for x in objective])
    S=torch.cat([x.argmax(-1) for x in geo])
    Hsh=shuffled(C,groups,exp)
    info={}
    for arm,c in ((CAUSAL,C),(STATIC,S),(HASH,Hsh)):
        dot=0.; geom=0.
        for g,(lo,hi) in enumerate(zip(limits[:-1],limits[1:],strict=True)):
            k=c[lo:hi,None]
            dot+=float((linear[g]-.5*diag[g]).gather(-1,k).sum())
            geom+=float(geo[g].gather(-1,k).sum())
        info[arm]={"nonzero_quantized_rows":int((c!=0).sum()),"nonzero_training_target_positions":int((c[y[y>=0]]!=0).sum()),
                   "estimated_conditional_nll_reduction_nats":dot,"static_geometry_gain":geom}
    info["support_actual_training_targets"]=int((y>=0).sum())
    info["conditional_baseline_training_nats"]=before_loss
    common={k:v.cpu().contiguous() for k,v in physical.items()}|{"centers":centers.cpu().contiguous()}
    base.seal(ROOT/"calibration.json",{"protocol_sha256":sha(LOCK),"fit_native_tokens":len(y),"student_body_calls":len(p["train"]),
               "teacher_body_calls":0,"backward_calls":0,"training":info})
    print("Physical tail direction assignment calibrated",info,flush=True)
    return {k:common|{"rows":pack(c).cpu()} for k,c in ((CAUSAL,C),(STATIC,S),(HASH,Hsh),(ZERO,torch.zeros_like(C)))}


def build(p,device):
    f=ROOT/"construction.json"
    if f.exists():
        x=base.read(f); verify(LOCK,x["protocol_sha256"]); return x["models"]
    t=fit(p,device)
    old=p["models"]["same_state_prior"]
    prior=Path(old["path"])
    retained={n:k for n,k in old["files"].items() if n!=dual.PAIR}
    output={}
    for name,values in t.items():
        path=WORK/name
        path.mkdir(parents=True,exist_ok=True)
        for n,d in retained.items():
            if not (path/n).exists():(path/n).hardlink_to(prior/n)
            verify(path/n,d)
        save_file(values,path/SIDE)
        check=load_file(path/SIDE)
        if not all(torch.equal(check[n],x) for n,x in values.items()):
            raise ValueError("Actual code and mixed dtype tensor bits changed")
        params=old["physical_parameters"]-2*D*R+sum(x.numel() for n,x in values.items() if n!="rows")
        bytes_=old["physical_weights_and_indices_bytes"]-(prior/dual.PAIR).stat().st_size+(path/SIDE).stat().st_size
        if bytes_>p["physical_budget"]:
            raise ValueError("Unsigned packed nibble model exceeded old physical bytes")
        man={"parameters":params,"bytes":bytes_,"support_sha256":p["scope_sha256"],
             "files":retained|{SIDE:sha(path/SIDE)}}
        base.seal(path/MANIFEST,man)
        output[name]=man|{"path":str(path),"manifest_sha256":sha(path/MANIFEST)}
    if len({r["bytes"] for r in output.values()})!=1:
        raise ValueError("True matched control budgets differed")
    base.seal(f,{"protocol_sha256":sha(LOCK),"calibration_sha256":sha(ROOT/"calibration.json"),"models":output})
    return output


def results(p,raw):
    rng=np.random.default_rng(20261231)
    table={}
    groups=("causal_nonzero","static_or_permute_only","uncoded_scope","outside_scope")
    for name,docs in p["docs"].items():
        ns=np.array([r["bytes"] for r in docs]); ids=[r["id"] for r in docs]
        draw=rng.integers(0,len(ids),(10000,len(ids))); unit=log(2)*ns[draw].sum(1)
        nll={}; attrs={}
        for role in ROLES:
            seq=raw[role][name]
            if [x["id"] for x in seq]!=ids or [x["bytes"] for x in seq]!=ns.tolist():
                raise ValueError("Native matched documents did not use exactly the same byte prefix")
            nll[role]=np.array([x["nll"] for x in seq])
            if role=="native49k": continue
            attrs[role]={}
            for key,g in zip(transfer.scriptwise.TARGET_GROUPS,groups,strict=True):
                rows=[x["same_id_target_groups"][key] for x in seq]
                attrs[role][g]={"count":sum(x["count"] for x in rows),"nll":sum(x["nll"] for x in rows)}
        for w in groups:
            if len({x[w]["count"] for x in attrs.values()})>1:
                raise ValueError("Common-ID target set was not aligned")
        paired={}
        for role in ARMS:
            paired[role]={}
            for comp in ROLES:
                if role==comp: continue
                d=nll[role]-nll[comp]
                paired[role][comp]={"delta_bpb":float(d.sum()/(log(2)*ns.sum())),
                                    "ci95":np.quantile(d[draw].sum(1)/unit,[.025,.975]).tolist()}
        table[name]={"documents":len(ids),"bpb":{k:float(v.sum()/(log(2)*ns.sum())) for k,v in nll.items()},
                     "paired":paired,"targets":attrs}
    base.seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"construction_sha256":sha(ROOT/"construction.json"),
              "raw_sha256":sha(ROOT/"per_document.json"),"native_forwards":len(ROLES)*sum(len(d) for d in p["docs"].values()),
              "domains":table})
    print("Physical broad coverage nibbles benchmark",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(gpu):
    p=freeze(); dev=f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        models=p["models"]|build(p,dev)
        docs=transfer.rate.encodings({"models":models,"docs":p["docs"]})
        basepath=Path(models["same_state_prior"]["path"])
        U=np.concatenate(dual.support(basepath,dual.GROUPED))
        label=np.full(V,3,dtype=np.uint8); label[U]=2
        for role,g in ((STATIC,1),(HASH,1),(CAUSAL,0)):
            u=load_file(Path(models[role]["path"])/SIDE)["rows"]
            label[U[unpack(u).numpy()!=0]]=g
        raw={}
        for role in ROLES:
            a=models[role]; location=Path(a["path"])
            if role in ARMS:
                verify(location/MANIFEST,a["manifest_sha256"]); model=load_model(location,dev)
            elif role=="same_state_prior":
                verify(location/"paired_state_adapter.json",a["manifest_sha256"]); model=odds.paired.load_adapter(location,dev)
            elif role==transfer.C4_FIT:
                verify(location/"wordstart_internal_mixing.json",a["manifest_sha256"]); model=mix.load_head(location,dev)
            else:
                verify(location/"model.safetensors",a["model_sha256"]); model=load_checkpoint(location,dev)
            mode="native49k" if role=="native49k" else "teacher"
            raw[role]=transfer.scriptwise.score(model,mode,docs,a.get("boundary_id",151643),label,dev)
            del model
            print("Actual broad packed role scored",role,flush=True)
        base.seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"native_roles":raw})
        results(p,raw)


@torch.inference_mode()
def probe(gpu):
    p=base.read(LOCK); x=base.read(ROOT/"construction.json")
    verify(LOCK,x["protocol_sha256"])
    dev=f"cuda:{gpu}"
    receipts=[]
    with odds.parent.lease(gpu):
        folder=Path(x["models"][CAUSAL]["path"])
        model=load_model(folder,dev)
        zero=load_model(Path(x["models"][ZERO]["path"]),dev)
        t=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        official=AutoTokenizer.from_pretrained(base.SOURCE,local_files_only=True)
        ids=model.lm_head.target
        rest=torch.ones(V,device=dev,dtype=torch.bool); rest[ids]=False
        for d,items in p["docs"].items():
            text=items[0]["text"][:120]
            inp=t(text,return_tensors="pt",add_special_tokens=False).input_ids.to(dev)
            assert inp[0].tolist()==official(text,add_special_tokens=False).input_ids
            y=model(inp,use_cache=True); z=zero(inp,use_cache=False)
            assert torch.equal(model.get_input_embeddings()(inp),zero.get_input_embeddings()(inp)) and torch.equal(y.logits[...,rest],z.logits[...,rest])
            first=y.logits[:,-1:].argmax(-1)
            latest=model(first,past_key_values=y.past_key_values,use_cache=True)
            flat=model(torch.cat((inp,first),1),use_cache=False).logits[:,-1,:]
            gen=model.generate(inp,attention_mask=torch.ones_like(inp),max_new_tokens=2,do_sample=False)[0,inp.size(1):].tolist()
            assert gen and gen==[int(first),int(latest.logits.argmax())][:len(gen)] and latest.logits.shape==(1,1,V)
            m1=torch.logsumexp(y.logits[...,ids].float(),-1)
            m2=torch.logsumexp(z.logits[...,ids].float(),-1)
            receipts.append({"locale":d,"old_native_ids":inp[0].tolist(),"generated":gen,
                             "input_and_outside_support_bitwise_zero":True,"cache_first_choice_parity":bool(latest.logits.argmax()==flat.argmax()),
                             "max_logit_cache_delta":float((flat.float()-latest.logits[:,0].float()).abs().max()),
                             "max_native_mass_delta":float((m1-m2).abs().max())})
    base.seal(ROOT/"native_probe.json",{"construction_sha256":sha(ROOT/"construction.json"),"checks":receipts})
    print("Independently recovered real compact nibble loader",sha(ROOT/"native_probe.json"),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","run","probe"))
    a.add_argument("--gpu",type=int,default=5)
    opts=a.parse_args(); torch.set_num_threads(6)
    {"freeze":freeze,"run":lambda:run(opts.gpu),"probe":lambda:probe(opts.gpu)}[opts.stage]()
