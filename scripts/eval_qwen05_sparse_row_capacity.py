"""Trade per-column int8 storage of the old head for local shared row residuals."""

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

from scripts import eval_qwen05_dual_bucket_readout as dual
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

base, odds, mix, transfer = dual.base, dual.odds, dual.mix, dual.transfer
ROOT=dual.ROOT/"sparse_row_capacity"
LOCK=ROOT/"protocol.json"
WORK=dual.WORK/"sparse_row_capacity"
ZERO,RANDOM,OUTPUT,TIED="int8_zero_rows","int8_random_rows","int8_signed_output","int8_signed_tied"
ARMS=(ZERO,RANDOM,OUTPUT,TIED)
ROLES=("teacher","native49k","same_state_prior",transfer.C4_FIT,ZERO,RANDOM,OUTPUT,TIED)
V,D,R=dual.V,dual.D,dual.RANK
BUDGETS=(256,144)
TOTAL=sum(BUDGETS)
SIDE="sparse_capacity.safetensors"
MANIFEST="sparse_capacity.json"
SALT="qwen05-sparse-row-capacity-v1"


def freeze():
    if LOCK.exists():
        p=base.read(LOCK)
        for name,d in p["sources"].items():
            path=Path(name)
            if sha(path)!=d and path.name=="protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path=path.with_name("nondeterministic_protocol.json")
            verify(path,d)
        return p
    latest=dual.freeze()
    inherited=dual.anchored.freeze()
    history=sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    rows=[r for f in history for r in mix.old.prior_rows(base.read(f))]
    rows += [json.loads(l) for f in transfer.OLD_C4 for l in f.read_text().splitlines()]
    prior_ids={r["id"] for r in rows}
    known=set()
    for r in rows:
        known.update(transfer.fingerprints(r["text"]))
    longlines={mix.ascii_cal.selection_identity(l) for r in rows for l in r["text"].splitlines() if len(l)>=48}
    hosts={r["canonical_host"] for r in rows if r.get("canonical_host")}
    hosts.update(r["canonical_hostname"] for f in transfer.PROVENANCE for r in base.read(f))
    for folder,key,spec in (("compression_cross_domain","wiki_c4_validation",transfer.C4),
                            ("query_frontier_confirmation","wiki_c4_confirmation",transfer.C4_SECOND)):
        x,_=transfer.previous_hosts(transfer.DATA/folder,key,spec)
        hosts.update(x)
    prior_hosts=len(hosts)
    _,_,_,_,qa,sa=base.vocabularies()
    forbidden=qa.keys()|sa.keys()

    def usable(t):
        return len(t.encode())>=128 and t==unicodedata.normalize("NFC",t) and not any(k in t for k in forbidden) and known.isdisjoint(transfer.fingerprints(t))

    docs={"c4":[]}
    for i,f in enumerate(dual.FILES_C4):
        verify(f,(transfer.C4,transfer.C4_SECOND)[i].sha256)
        n=0
        for _,row,h,z,url in transfer.ranked_rows(f,f"{SALT}/{i}"):
            text=z.encode()[:base.BYTE_CAP].decode(errors="ignore")
            if h in hosts or not usable(text):
                continue
            docs["c4"].append({"id":f"official-c4-en-validation-{i:05d}/sparse/{row}","canonical_host":h,"url":url,
                               "text":text,"bytes":len(text.encode())})
            known.update(transfer.fingerprints(text)); hosts.add(h)
            n+=1
            if n==96:
                break
        if n!=96:
            raise ValueError("Require 96 completely unused original C4 hosts per source validation shard")
    for d,n in (("ewt",48),("zh",24),("ar",24)):
        docs[d]=[]
        key=lambda row:sha256(f"{SALT}/{d}/{row['id']}".encode()).digest()
        for r in sorted(dual.anchored.guard_rows(d),key=key):
            text=r["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            if r["id"] in prior_ids or not usable(text):
                continue
            if d in ("zh","ar") and any(mix.ascii_cal.selection_identity(l) in longlines for l in text.splitlines() if len(l)>=48):
                continue
            docs[d].append({"id":r["id"],"text":text,"bytes":len(text.encode())})
            known.update(transfer.fingerprints(text))
            if len(docs[d])==n:
                break
        if len(docs[d])!=n:
            raise ValueError(f"Require {n} genuinely fresh {d} excerpts")
    prior=Path(latest["baselines"]["same_state_prior"]["path"])
    plan={"docs":docs,"train":inherited["train_archived"]["fit_extended"],"roles":ROLES,"candidate_roles":ARMS,
          "excluded_hosts":prior_hosts,"excluded_text_records":len(rows),
          "existing_models":latest["baselines"],"unsigned_source_support":dual.support_sha(dual.support(prior,dual.GROUPED)),
          "baseline_budget_weights_and_indices":latest["same_state_byte_cap"],
          "unsigned_row_counts":list(BUDGETS),"construction_body_positions":8192,
          "design":"Quantize existing A/B old final adapter to symmetric per-column int8 with bf16 scales; preserve its runtime "
                   "mass anchor and behavior approximation. Use released scalar capacity to store 400 independent real BF16 "
                   "32-dimensional residual coefficient rows with int32 full original logical IDs. Fixed candidate rows are "
                   "compressed ASCII word starts (256) and continuation letters (144). Dictionary is column-normalized "
                   "decoded A concatenated with B, no saved new full-width basis. Projection of teacher minus original "
                   "shared physical row via actual student residual-state PSD geometry. Predeclared signed scale in [-.5,.5] "
                   "from .5 teacher readout on identical current h + .5 observed next token against old quantized head, "
                   "centered inside ASCII. Use diagonal softmax quadratic plus 0.05 ridge then rank by estimated gain. "
                   "Random support selects via prelocked salted ID order with exact lexical, original-ID-band and real readout exposure-quartile counts and same math. "
                   "Zero takes same physical row IDs as learned but zero coefficients. Output-only and tied share same sparse "
                   "weights and indices. Output mass preserves original ASCII total, only tied arm alters input row usage.",
          "gates":"C4 proposed matched repair needs paired upper<=0 versus quantized zero and original BF16 same-state. "
                  "Semantic support must show versus equal random support. Strict close native49k only on same paired <=0. "
                  "EWT, zh, ar upper<=+.01 versus original BF16. No source choices from new evaluation.",
          "sources":{str(f):sha(f) for f in (Path(__file__),Path(dual.__file__),Path(odds.paired.__file__),Path(mix.lex.__file__),
                     Path(transfer.scriptwise.__file__),*dual.FILES_C4,odds.ENGLISH,dual.anchored.ZH,dual.anchored.AR,
                     *history,*transfer.OLD_C4,*transfer.PROVENANCE,prior/dual.PAIR,prior/"paired_state_adapter.json")}}
    ROOT.mkdir(parents=True,exist_ok=True)
    base.seal(LOCK,plan)
    print("Storage reallocation locked",sha(LOCK),{k:len(x) for k,x in docs.items()},flush=True)
    return base.read(LOCK)


def quantize(A):
    scale=(A.float().abs().amax(0)/127).clamp_min(1e-9).bfloat16()
    q=(A.float()/scale.float()).round().clamp(-127,127).to(torch.int8).contiguous()
    return q,scale.contiguous()


def dequant(q,scale):
    return q.to(torch.bfloat16)*scale


def dictionary(values):
    A,B=(dequant(values[k],values[s]) for k,s in (("state_q","state_scale"),("word_q","word_scale")))
    dictionary=torch.cat((A.float(),B.float()),dim=1)
    dictionary=F.normalize(dictionary,dim=0).contiguous()
    return A,B,dictionary


def decoded(model,values):
    A,B,basis=dictionary(values)
    word,rows,_=odds.paired.physical_wordstart(Path(model._sparse_source),A.device)
    projected=(rows@B.double()).bfloat16()
    return A,word,projected,basis


def shift_output(prior,A,W,proj,h,ids=None,rows=None):
    logits=prior(h)
    relevant=logits.index_select(-1,prior.eligible).float()
    z=torch.logsumexp(relevant,-1)
    position=torch.full((V,),-1,dtype=torch.long,device=h.device)
    position[prior.eligible]=torch.arange(len(prior.eligible),device=h.device)
    correction=F.linear(F.linear(h,A.T),proj).float().clamp(-2.,2.)
    updated=relevant.index_add(-1,position[W],correction)
    if ids is not None:
        updated.index_add_(-1,position[ids],F.linear(h,rows).float())
    return logits.index_copy_(-1,prior.eligible,(updated-(torch.logsumexp(updated,-1)-z)[...,None]).bfloat16())


class SparseInput(nn.Module):
    def __init__(self,original,ids,delta):
        super().__init__()
        self.original=original
        index=torch.full((V,),-1,dtype=torch.long,device=ids.device)
        index[ids]=torch.arange(len(ids),device=ids.device)
        self.register_buffer("index",index,persistent=False)
        self.register_buffer("patch",delta,persistent=False)

    @property
    def weight(self):
        return self.original.weight

    def forward(self,id_):
        X=self.original(id_)
        flat=X.view(-1,D)
        actual=self.index[id_.flatten()]
        rows=(actual>=0).nonzero().flatten()
        flat[rows]=(flat[rows].float()+self.patch[actual[rows]].float()).bfloat16()
        return X


class SparseHead(nn.Module):
    def __init__(self,prior,physical,computed,rows):
        super().__init__()
        self.prior=prior
        values={k:v for k,v in physical.items() if k!="ids"}
        for name,T in values.items():
            self.register_parameter(name,nn.Parameter(T,requires_grad=False))
        A,word,projection,basis=computed
        position=torch.full((V,),-1,device=A.device,dtype=torch.long)
        position[prior.eligible]=torch.arange(len(prior.eligible),device=A.device)
        idx=physical["ids"].long()
        if (position[idx]<0).any():
            raise ValueError("Sparse signed teacher row escaped the old fixed ASCII gauge")
        for name,buf in (("dequant_state",A),("word_remap",position[word]),("compact_W_projection",projection),
                         ("sparse_remap",position[idx]),("rows",rows)):
            self.register_buffer(name,buf,persistent=False)

    @property
    def weight(self):
        return self.prior.weight

    def forward(self,h):
        l=self.prior(h)
        original=l.index_select(-1,self.prior.eligible).float()
        prior=torch.logsumexp(original,-1)
        w=F.linear(F.linear(h,self.dequant_state.T),self.compact_W_projection).float().clamp(-2.,2.)
        r=F.linear(h,self.rows).float()
        out=original.index_add(-1,self.word_remap,w).index_add_(-1,self.sparse_remap,r)
        gauge=torch.logsumexp(out,-1)-prior
        return l.index_copy_(-1,self.prior.eligible,(out-gauge[...,None]).bfloat16())


def load_sparse(path,device):
    path=Path(path)
    m=base.read(path/MANIFEST)
    for f,d in m["files"].items():
        verify(path/f,d)
    physical=load_file(path/SIDE,device=device)
    if (physical["ids"].dtype!=torch.int32 or len(physical["ids"])!=TOTAL or
            physical["coefficients"].shape!=(TOTAL,2*R) or physical["coefficients"].dtype!=torch.bfloat16 or
            any(physical[n].shape!=(D,R) or physical[n].dtype!=torch.int8 for n in ("state_q","word_q")) or
            any(physical[n].shape!=(R,) or physical[n].dtype!=torch.bfloat16 for n in ("state_scale","word_scale"))):
        raise ValueError("Actual persisted weight and index dtypes or capacities changed")
    model=mix.lex.load_lexical(path,device)
    model._sparse_source=str(path)
    data=decoded(model,physical)
    rows=(physical["coefficients"].float()@data[-1].T).bfloat16()
    model.set_output_embeddings(SparseHead(model.lm_head,physical,data,rows))
    if m["mode"]==TIED:
        model.set_input_embeddings(SparseInput(model.get_input_embeddings(),physical["ids"].long(),rows))
    if (sum(w.numel() for w in model.parameters())!=m["parameters"] or
            model.get_input_embeddings().weight is not model.get_output_embeddings().weight):
        raise ValueError("Old shared exact storage or actual mixed-dtype scalar count changed")
    return model.eval()


def choose_rows(candidates,cut,gradient,diag,exposure,which):
    bank=np.array(candidates.cpu(),dtype=np.int64)
    value=which.cpu().numpy()
    observed=exposure.cpu().numpy()
    trained=[]; randoms=[]; count=[]
    for ids,n in zip(cut,BUDGETS,strict=True):
        ix=np.searchsorted(bank,ids)
        order=ix[np.lexsort((bank[ix],-value[ix]))[:n]]
        trained.extend(order.tolist())
        bands=np.searchsorted(np.quantile(observed[ix],[.25,.5,.75]),observed[ix],side="right")
        keys={int(i):(int(bank[i]//32768),int(c)) for i,c in zip(ix,bands,strict=True)}
        wanted={k:0 for k in keys.values()}
        for i in order:
            wanted[keys[int(i)]]+=1
        for key,N in sorted(wanted.items()):
            if not N:
                continue
            available=[int(i) for i in ix if keys[int(i)]==key]
            selected=sorted(available,key=lambda j:sha256(f"{SALT}/control/{bank[j]}".encode()).digest())[:N]
            randoms.extend(selected)
        count.append({"set_rows":len(ids),"selected":len(order),"sum_gradient_signed":float(gradient[order].sum()),
                      "quadratic_total":float(diag[order].sum()),"exposure_on_chosen":float(exposure[order].sum())})
    return trained,randoms,count


def fit(p,device):
    src=Path(p["existing_models"]["same_state_prior"]["path"])
    old=load_file(src/dual.PAIR,device=device)
    A_q,A_scale=quantize(old["state_analysis"]); B_q,B_scale=quantize(old["word_readout"])
    quant={"state_q":A_q,"state_scale":A_scale,"word_q":B_q,"word_scale":B_scale}
    model=mix.lex.load_lexical(src,device)
    model._sparse_source=str(src)
    A,W,projection,dict_=decoded(model,quant)
    head=model.lm_head
    support=dual.support(src,dual.GROUPED)
    if dual.support_sha(support)!=p["unsigned_source_support"]:
        raise ValueError("Parent archived candidate support changed")
    U=torch.from_numpy(np.sort(np.concatenate(support))).to(device)
    src_teacher=Path(p["existing_models"]["teacher"]["path"])/"model.safetensors"
    verify(src_teacher,p["existing_models"]["teacher"]["model_sha256"])
    E=load_file(src_teacher)[base.EMBED].to(device)
    T_u,T_a=E[U],E[head.eligible]
    teacher_rows=T_u.double()
    student_rows=dual.original_rows(model,U)
    H=[]; labels=[]
    for d in p["train"]:
        x=torch.tensor([[151643,*d["native_ids"][:-1]]],device=device)
        H.append(model.model(x,use_cache=False).last_hidden_state[0])
        labels.extend(d["native_ids"])
    H=torch.cat(H)
    if H.shape!=(8192,D):
        raise ValueError("Need actual locked 8192 native positions")
    X=H.double()
    C=X.T@X/len(X)
    C=.5*C/C.diag().mean()+.5*torch.eye(D,dtype=torch.float64,device=device)
    B=dict_.double()
    actual=B.T@C@B
    actual.diagonal().add_(.001*actual.diag().mean())
    trig=torch.linalg.cholesky(actual)
    coefficients=torch.cholesky_solve(((teacher_rows-student_rows)@C@B).T.contiguous(),trig).T.float()
    delta=(coefficients@dict_.T).contiguous()
    inv=torch.full((V,),-1,dtype=torch.long,device=device)
    inv[U]=torch.arange(len(U),device=device)
    positions=inv[torch.tensor(labels,device=device)]
    score=torch.zeros(len(U),device=device,dtype=torch.float64)
    diag=torch.zeros_like(score)
    exposure=torch.zeros_like(score)
    for h,y in zip(H.split(64),positions.split(64),strict=True):
        z=shift_output(head,A,W,projection,h).float()
        ps=(z[:,U]-torch.logsumexp(z[:,head.eligible],-1,keepdim=True)).exp()
        pt=(F.linear(h,T_u).float()-torch.logsumexp(F.linear(h,T_a).float(),-1,keepdim=True)).exp()
        derivative=F.linear(h.float(),delta)
        value=((.5*pt-ps)*derivative).sum(0).double()
        actual_hit=y>=0
        if actual_hit.any():
            value.index_add_(0,y[actual_hit],.5*derivative[actual_hit,y[actual_hit]].double())
        score+=value
        diag+=(ps*(1-ps)*derivative.square()).sum(0).double()
        exposure+=(.5*(ps+pt)).sum(0).double()
    radius=(score/(diag+.05)).clamp(-.5,.5)
    risk=score*radius-.5*(diag+.05)*radius.square()
    selected,random,stats=choose_rows(U,support,score,diag,exposure,risk)
    maps={}
    details={}
    for name,index in ((OUTPUT,selected),(RANDOM,random)):
        ids=U[index]; c=(coefficients[index]*radius[index,None].float()).bfloat16()
        order=ids.argsort()
        ids=ids[order].to(torch.int32).cpu().contiguous()
        c=c[order].cpu().contiguous()
        if len(torch.unique(ids))!=TOTAL or c.shape!=(TOTAL,2*R):
            raise ValueError("An actual 400-entry equal-byte sparse array could not be materialized")
        maps[name]={"ids":ids,"coefficients":c}
        raw_sign=radius[index]
        details[name]={"predicted_quadratic_gain_nats":float(risk[index].sum()),"negative_scales":int((raw_sign<0).sum()),
                       "positive_scales":int((raw_sign>0).sum()),"sum_ASCII_probability_per_position":float(exposure[index].sum()/len(H)),
                       "real_fit_token_matches":int(torch.isin(positions,torch.tensor(index,device=device)).sum()),
                       "median_abs_signed_scale":float(raw_sign.abs().median())}
    common={k:v.cpu().contiguous() for k,v in quant.items()}
    maps[TIED]=maps[OUTPUT]
    maps[ZERO]={"ids":maps[OUTPUT]["ids"],"coefficients":torch.zeros_like(maps[OUTPUT]["coefficients"])}
    A_new,B_new,_=dictionary(quant)
    err={"state_relative_RMSE":float((A_new.float()-old["state_analysis"].float()).norm()/old["state_analysis"].float().norm()),
         "word_relative_RMSE":float((B_new.float()-old["word_readout"].float()).norm()/old["word_readout"].float().norm())}
    base.seal(ROOT/"calibration.json",{"protocol_sha256":sha(LOCK),"native_training_positions":len(H),
              "native_student_body_calls":len(p["train"]),"native_teacher_body_calls":0,"model_backwards":0,
              "signed_arms":details,"quantization_error":err,"selector_group_stats":stats,
              "calibration_overlap_selected_vs_random":len(set(selected)&set(random))})
    print("Trained local sparse residual support",details,"quantization",err,flush=True)
    return {k:common|v for k,v in maps.items()}


def build(p,device):
    path=ROOT/"construction.json"
    if path.exists():
        r=base.read(path)
        verify(LOCK,r["protocol_sha256"])
        return r["models"]
    arrays=fit(p,device)
    original=p["existing_models"]["same_state_prior"]
    src=Path(original["path"])
    retained={k:h for k,h in original["files"].items() if k!=dual.PAIR}
    built={}
    for name,model_weights in arrays.items():
        entry=WORK/name
        entry.mkdir(parents=True,exist_ok=True)
        for k,h in retained.items():
            if not (entry/k).exists():
                (entry/k).hardlink_to(src/k)
            verify(entry/k,h)
        save_file(model_weights,entry/SIDE)
        check=load_file(entry/SIDE)
        if set(check)!=set(model_weights) or any(not torch.equal(check[k],x) for k,x in model_weights.items()):
            raise ValueError("Real sparse scalars or indices changed in serialization")
        count=original["physical_parameters"]-2*D*R+sum(x.numel() for k,x in model_weights.items() if k!="ids")
        size=original["physical_weights_and_indices_bytes"]-(src/dual.PAIR).stat().st_size+(entry/SIDE).stat().st_size
        if size>p["baseline_budget_weights_and_indices"]:
            raise ValueError("Actual stored mixed precision residual model exceeds original weight/index budget")
        m={"mode":name,"parameters":count,"bytes":size,"files":retained|{SIDE:sha(entry/SIDE)},
           "residual_storage_rows":TOTAL,"storage_rank":2*R,"physical_dtypes":{k:str(x.dtype) for k,x in check.items()}}
        base.seal(entry/MANIFEST,m)
        built[name]=m|{"path":str(entry),"manifest_sha256":sha(entry/MANIFEST)}
    if len({r["bytes"] for r in built.values()})!=1 or len({r["parameters"] for r in built.values()})!=1:
        raise ValueError("True stored bytes or trainable shapes differ between new variant arms")
    if built[TIED]["files"][SIDE]!=built[OUTPUT]["files"][SIDE]:
        raise ValueError("Output-only versus tied comparison changed physical values")
    base.seal(path,{"protocol_sha256":sha(LOCK),"calibration_sha256":sha(ROOT/"calibration.json"),"models":built})
    return built


def summarize(p,raw,labels):
    rng=np.random.default_rng(20261229)
    results={}
    for d,docs in p["docs"].items():
        n=np.array([row["bytes"] for row in docs])
        keys=[row["id"] for row in docs]
        draws=rng.integers(0,len(docs),(10000,len(docs)))
        divisor=log(2)*n[draws].sum(1)
        scores={}; groups={}
        for name in ROLES:
            rows=raw[name][d]
            if [r["id"] for r in rows]!=keys or [r["bytes"] for r in rows]!=n.tolist():
                raise ValueError("Actual models changed held evaluation document bytes")
            scores[name]=np.array([r["nll"] for r in rows])
            if name=="native49k":
                continue
            groups[name]={}
            for key,long in zip(transfer.scriptwise.TARGET_GROUPS,labels,strict=True):
                selected=[r["same_id_target_groups"][key] for r in rows]
                groups[name][long]={"count":sum(r["count"] for r in selected),"nll":sum(r["nll"] for r in selected)}
        for q in labels:
            if len({a[q]["count"] for a in groups.values()})!=1:
                raise ValueError("Same native tokenizer target inventory changed across packed models")
        pair={}
        for model in (OUTPUT,TIED,RANDOM,ZERO):
            pair[model]={}
            for baseline in ROLES:
                if model==baseline:
                    continue
                terms=scores[model]-scores[baseline]
                pair[model][baseline]={"delta_bpB":float(terms.sum()/(log(2)*n.sum())),
                                       "paired95":np.quantile(terms[draws].sum(1)/divisor,[.025,.975]).tolist()}
        results[d]={"bpb":{r:float(y.sum()/(log(2)*n.sum())) for r,y in scores.items()},
                    "paired":pair,"target_breakdown":groups,"documents":len(docs)}
    base.seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"construction_sha256":sha(ROOT/"construction.json"),
              "raw_sha256":sha(ROOT/"per_document.json"),"domains":results,
              "native_assessment_forwards":len(ROLES)*sum(len(d) for d in p["docs"].values())})
    print("Physical sparse allocation complete",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(gpu):
    p=freeze()
    dev=f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        m=p["existing_models"]|build(p,dev)
        docs=transfer.rate.encodings({"models":m,"docs":p["docs"]})
        labels=np.full(V,3,dtype=np.uint8)
        w,c=dual.support(Path(m["same_state_prior"]["path"]),dual.GROUPED)
        labels[w]=2
        labels[c]=2
        wanted=load_file(Path(m[OUTPUT]["path"])/SIDE)["ids"].long().numpy()
        other=load_file(Path(m[RANDOM]["path"])/SIDE)["ids"].long().numpy()
        labels[other]=1
        labels[wanted]=0
        label_names=("targeted_sparse_support","random_only_support","other_ASCII_tail_support","untouched_rest")
        raw={}
        for name in ROLES:
            a=m[name]
            path=Path(a["path"])
            if name in ARMS:
                verify(path/MANIFEST,a["manifest_sha256"]); model=load_sparse(path,dev)
            elif name=="same_state_prior":
                verify(path/"paired_state_adapter.json",a["manifest_sha256"]); model=odds.paired.load_adapter(path,dev)
            elif name==transfer.C4_FIT:
                verify(path/"wordstart_internal_mixing.json",a["manifest_sha256"]); model=mix.load_head(path,dev)
            else:
                verify(path/"model.safetensors",a["model_sha256"]); model=load_checkpoint(path,dev)
            mode="native49k" if name=="native49k" else "teacher"
            raw[name]=transfer.scriptwise.score(model,mode,docs,a.get("boundary_id",151643),labels,dev)
            del model
            print("Scored real signed sparse capacity",name,flush=True)
        base.seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"results":raw})
        summarize(p,raw,label_names)


@torch.inference_mode()
def probe(gpu):
    p=base.read(LOCK)
    r=base.read(ROOT/"construction.json")
    verify(LOCK,r["protocol_sha256"])
    device=f"cuda:{gpu}"
    records=[]
    with odds.parent.lease(gpu):
        path=Path(r["models"][TIED]["path"])
        verify(path/MANIFEST,r["models"][TIED]["manifest_sha256"])
        model=load_sparse(path,device)
        output=load_sparse(Path(r["models"][OUTPUT]["path"]),device)
        stock=odds.paired.load_adapter(Path(p["existing_models"]["same_state_prior"]["path"]),device)
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        official=AutoTokenizer.from_pretrained(base.SOURCE,local_files_only=True)
        selected_id=int(load_file(path/SIDE)["ids"][0])
        for name,rows in p["docs"].items():
            text=rows[0]["text"][:112]
            x=tok(text,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
            assert x[0].tolist()==official(text,add_special_tokens=False).input_ids
            s=stock.get_input_embeddings()(x)
            a=output.get_input_embeddings()(x)
            assert torch.equal(s,a)
            picked_row=model.lm_head.rows[0:1]
            witness=x.new_tensor([[selected_id]])
            actual=model.get_input_embeddings()(witness)
            source=stock.get_input_embeddings()(witness)
            assert torch.equal(actual,(source.float()+picked_row.float()).bfloat16())
            y=model(x,use_cache=True)
            one=y.logits[:,-1:].argmax(-1)
            step=model(one,past_key_values=y.past_key_values,use_cache=True)
            whole=model(torch.cat((x,one),1),use_cache=False).logits[:,-1]
            gen=model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=2,do_sample=False)[0,x.size(1):].tolist()
            expect=[int(one),int(step.logits.argmax())]
            if not gen or gen!=expect[:len(gen)] or step.logits.shape!=(1,1,V):
                raise ValueError("Native actual sparse-row cached decode mismatch")
            records.append({"locale":name,"native_ids":x[0].tolist(),"continuation":gen,
                            "output_only_input_bitwise_old":True,"explicit_tied_row_residual_correct":True,
                            "cached_full_same_top1":bool(step.logits.argmax()==whole.argmax()),
                            "max_cache_full_logit_diff":float((step.logits[:,0].float()-whole.float()).abs().max())})
    base.seal(ROOT/"native_probe.json",{"construction_sha256":sha(ROOT/"construction.json"),"checks":records})
    print("Genuine physical sparse reconstruction verified",sha(ROOT/"native_probe.json"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","probe"))
    cli.add_argument("--gpu",type=int,default=5)
    a=cli.parse_args()
    torch.set_num_threads(6)
    {"freeze":freeze,"run":lambda:run(a.gpu),"probe":lambda:probe(a.gpu)}[a.stage]()
