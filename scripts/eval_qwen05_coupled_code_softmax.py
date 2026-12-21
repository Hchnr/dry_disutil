"""Refit signed code prototypes under the exact shared probability normalization."""

import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_broad_tail_codebook as broad
from scripts import repack_qwen05_broad_tail_codebook as packed
from scripts.ifeval_run import sha, verify
from scripts.compression_nll import load_checkpoint

base,dual,odds,transfer=broad.base,broad.dual,broad.odds,broad.transfer
ROOT=broad.ROOT/"coupled_code_softmax"
WORK=broad.WORK/"coupled_code_softmax"
LOCK=ROOT/"protocol.json"
EXACT,DIAG,OLD,DUAL="coupled_exact","matched_diagonal","previous_causal","previous_ewt_dual"
ARMS=(EXACT,DIAG)
ROLES=("teacher","native49k",OLD,DUAL,"c4_matched",DIAG,EXACT)
RIDGE,BOX,DOSE=.005,.12,.18
SALT="qwen05-coupled-code-refit-v1"


def choose_ewt(old):
    tokenizer=AutoTokenizer.from_pretrained(base.SOURCE,local_files_only=True)
    used={r["id"] for r in old}
    seen=set()
    for r in old: seen.update(transfer.fingerprints(r["text"]))
    pool=broad.dual.anchored.guard_rows("ewt")
    ordered=sorted(pool,key=lambda row:sha256(f"{SALT}/{row['id']}".encode()).digest())
    chosen=[]
    for row in ordered:
        if row["id"] in used or len(row["text"])<1500 or not seen.isdisjoint(transfer.fingerprints(row["text"])):
            continue
        ids=tokenizer(row["text"],add_special_tokens=False).input_ids[:512]
        if len(ids)!=512:
            continue
        chosen.append({"id":row["id"],"text":tokenizer.decode(ids,clean_up_tokenization_spaces=False),
                       "native_ids":ids,"original_text_sha256":sha256(row["text"].encode()).hexdigest()})
        seen.update(transfer.fingerprints(row["text"]))
        if len(chosen)==8: break
    if len(chosen)!=8:
        raise ValueError("Need eight untouched English-EWT author-train articles")
    return chosen


def freeze():
    if LOCK.exists():
        p=base.read(LOCK)
        for n,h in p["source_sha256"].items():
            path=Path(n)
            if sha(path)!=h and path.name=="protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path=path.with_name("nondeterministic_protocol.json")
            verify(path,h)
        return p
    original=broad.freeze()
    locked_pack=base.read(packed.ROOT/"construction.json")
    prior=locked_pack["models"][broad.CAUSAL]
    pre=base.read(dual.ROOT/"construction.json")["models"][dual.GROUPED]
    loc=Path(prior["path"])
    verify(loc/packed.MANIFEST,prior["manifest_sha256"])
    verify(loc/packed.SIDE,prior["files"][packed.SIDE])
    verify(Path(pre["path"])/dual.MANIFEST,pre["manifest_sha256"])
    previous=sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    past=[r for f in previous for r in broad.mix.old.prior_rows(base.read(f))]
    past += [json.loads(l) for f in transfer.OLD_C4 for l in f.read_text().splitlines()]
    ewt=choose_ewt(past)
    docs,hosts=broad.held_docs(past+ewt)
    sources=(Path(__file__),Path(broad.__file__),Path(packed.__file__),Path(dual.__file__),Path(transfer.scriptwise.__file__),
             packed.ROOT/"construction.json",dual.ROOT/"construction.json",loc/packed.SIDE,loc/packed.MANIFEST,
             odds.ENGLISH,broad.ZH,dual.anchored.AR,*dual.FILES_C4,*previous,*transfer.OLD_C4,*transfer.PROVENANCE)
    p={"docs":docs,"training":{"c4":original["train"],"ewt":ewt},
       "models":original["models"]|{OLD:prior,DUAL:pre},"support_sha256":original["scope_sha256"],"roles":ROLES,
       "frozen_byte_budget":prior["bytes"],"historical_hosts_excluded":hosts,"earlier_Text_rows":len(past),
       "source_sha256":{str(n):sha(n) for n in sources},
       "method":"Keep existing implicit nibble assignments, signed sharing, word dictionary, input/body, and literal BF16 codebook size. "
                "Aggregate previous complete native-logit tail support into exactly 32 code classes. One convex fit models exact common "
                "log-partition over those classes at every frozen actual student state; a matched diagonal-class Hessian erases only "
                "competition between different classes near the same original prototypes. Final loss is .60 C4 + .40 EWT weighted by "
                "real original UTF8 bytes in each domain. Natural matching target receives .75, teacher soft target weighted by actual matched "
                "tail mass .25. Increase support only when the next native token belongs to life-fixed tail. Ridge .005, per-RMS coefficient "
                "trust box .12, train-only EWT natural NLL guard and equal actual BF16 RMS of at most .18. Use 8192 existing C4 TRAIN "
                "positions and 4096 unrelated EWT author TRAIN positions; never expose held out results for selection. No changes to 49k comparator.",
       "gate":"Strict C4 upper <=0 versus native49k closes gap; independently compare with archived same-byte causal and diagonal. "
               "EWT paired upper <=+.01 versus archived EWT dual, record strict zero-regression separately; zh/ar upper <=+.01 "
               "versus archived same-byte causal. Actual native embeddings and weights are audited."}
    ROOT.mkdir(parents=True,exist_ok=True)
    base.seal(LOCK,p)
    print("Exact code group softmax plan",sha(LOCK),{d:len(v) for d,v in docs.items()},flush=True)
    return base.read(LOCK)


def collect(p,device):
    path=Path(p["models"][OLD]["path"])
    student=broad.mix.lex.load_lexical(path,device)
    student._sparse_source=str(path)
    vals=load_file(path/packed.SIDE,device=device)
    old=packed.expand(vals["positive_and_mean"])
    A,W,P,basis=broad.sparse.decoded(student,vals)
    oldrows=(old.reshape(32,2*broad.R).float()@basis.T).bfloat16()
    groups=dual.support(path,dual.GROUPED)
    if dual.support_sha(groups)!=p["support_sha256"]:
        raise ValueError("Frozen group assignment / support hash changed")
    ids=torch.from_numpy(np.concatenate(groups)).to(device)
    code=broad.unpack(vals["rows"])
    code[len(groups[0]):]+=16
    ids_to=torch.full((broad.V,),-1,dtype=torch.long,device=device)
    ids_to[ids]=code
    e=student.lm_head.eligible
    f=Path(p["models"]["teacher"]["path"])/"model.safetensors"
    verify(f,p["models"]["teacher"]["model_sha256"])
    E=load_file(f)[base.EMBED].to(device)
    teacher_target,teacher_ascii=E[ids],E[e]
    results={}; calls=0
    for name,docs in p["training"].items():
        runs=[]; ys=[]
        denominator=sum(len(r["text"].encode()) for r in docs)
        for row in docs:
            h=torch.tensor([[151643,*row["native_ids"][:-1]]],device=device)
            runs.append(student.model(h,use_cache=False).last_hidden_state[0])
            ys.extend(row["native_ids"]); calls+=1
        H=torch.cat(runs)
        Y=ids_to[torch.tensor(ys,device=device)]
        raw=[]; q=[]
        for h in H.split(64):
            unadjusted=broad.sparse.shift_output(student.lm_head,A,W,P,h).index_select(-1,ids).float()
            b=odds.group_lse(unadjusted,code,32)+F.linear(h,oldrows).float()
            raw.append(b)
            t=F.linear(h,teacher_target).float()
            t_group=odds.group_lse(t,code,32)
            t_full=torch.logsumexp(F.linear(h,teacher_ascii).float(),-1,keepdim=True)
            q.append((t_group-t_full).exp())
        b=torch.cat(raw).double().clamp_min(-1e12)
        teacher=torch.cat(q).double()
        true=torch.zeros_like(teacher)
        active=Y>=0
        true[active,Y[active]]=1.
        if not torch.isfinite(b).all():
            raise ValueError("Archived native code group aggregates contain non-finite values.")
        labels=.75*true+.25*teacher
        total=labels.sum(-1)
        results[name]={"raw":b,"goals":labels,"mass":total,"gold":true,"selected":active,
                       "fit_byte_count":denominator,"H":H,"origin_logits":F.linear(H,oldrows).double(),
                       "context_latent":H.double()@basis.double()}
    if sum(len(x["H"]) for x in results.values())!=12288 or calls!=24:
        raise ValueError("Body data changed from the exact 8192+4096 native tokens")
    return vals,basis,results,calls


def expand_scores(t):
    z=t.reshape(-1,2,8)
    return torch.cat((z[:,:,:1]*0,z[:,:,:7],-z[:,:,:7],z[:,:,7:]),dim=-1).reshape(-1,32)


def reduce_sign(t,diagonal=False):
    z=t.reshape(-1,2,16)
    v=z[:,:,8:15] if diagonal else -z[:,:,8:15]
    return torch.cat((z[:,:,1:8]+v,z[:,:,15:16]),dim=-1).reshape(-1,16)


def solve(vals,basis,data):
    device=basis.device
    X=torch.cat([t["context_latent"] for t in data.values()])
    normalizer=X.square().mean(0).sqrt().clamp_min(.05)
    prepared=[]
    amounts={"c4":.60,"ewt":.40}
    for name,t in data.items():
        b,p,gold,w=t["raw"],t["raw"].softmax(-1),t["gold"],t["mass"]
        x=t["context_latent"]/normalizer
        weight=amounts[name]/t["fit_byte_count"]
        g=reduce_sign(w[:,None]*p-t["goals"])
        curvature=reduce_sign(w[:,None]*p*(1-p),True)
        hess=(x.T.unsqueeze(0)*(curvature.T.unsqueeze(1)))@x
        prepared.append({"name":name,"t":t,"b":b,"p":p,"x":x,"gold":gold,"weight":weight,
                         "g":g.T@x,"H":hess,"baseline_Z":torch.logsumexp(b,-1)})
    def obj(vec,coupled):
        theta=torch.as_tensor(vec,device=device).reshape(16,2*broad.R)
        val=theta.square().sum()*(.5*RIDGE)
        grad=RIDGE*theta
        for t in prepared:
            rate=t["weight"]
            if coupled:
                adjustment=expand_scores(t["x"]@theta.T)
                new=t["b"]+adjustment
                wgt=t["t"]["mass"]
                value=(wgt*(torch.logsumexp(new,-1)-t["baseline_Z"])-(t["t"]["goals"]*adjustment).sum(-1)).sum()
                defined=reduce_sign(wgt[:,None]*new.softmax(-1)-t["t"]["goals"]).T@t["x"]
            else:
                h=(t["H"]@theta.unsqueeze(-1)).squeeze(-1)
                value=((t["g"]+.5*h)*theta).sum()
                defined=t["g"]+h
            val+=rate*value
            grad+=rate*defined
        return float(val),grad.flatten().cpu().numpy()

    zero=np.zeros(16*2*broad.R)
    unconstrained={}
    for role,coupled in ((EXACT,True),(DIAG,False)):
        fit=minimize(lambda u:obj(u,coupled),zero,jac=True,method="L-BFGS-B",bounds=[(-BOX,BOX)]*len(zero),
                     options={"maxiter":100,"gtol":1e-6,"ftol":1e-11})
        if not fit.success:
            raise ValueError(f"New frozen convex solve failed: {fit.message}")
        uncert=torch.tensor(fit.x,device=device).view(2,8,2*broad.R)/normalizer
        unconstrained[role]=(uncert,fit.nfev,float(fit.fun))

    old=vals["positive_and_mean"]
    def actual(theta,scale):
        c=(old.float()+scale*theta.float()).bfloat16()
        new_w=(packed.expand(c).reshape(32,2*broad.R).float()@basis.T).bfloat16()
        actual=[]
        for entry in prepared:
            t=entry["t"]
            d=F.linear(t["H"],new_w).double()-t["origin_logits"]
            p=entry["p"]
            mean=(p*d).sum(-1)
            dose=((p*d.square()).sum(-1)-mean.square()).mean()
            affected=entry["gold"].sum(-1)
            step=(torch.logsumexp(entry["b"]+d,-1)-entry["baseline_Z"])
            obs=(affected*step-(entry["gold"]*d).sum(-1)).sum()
            mixed=(t["mass"]*step-(t["goals"]*d).sum(-1)).sum()
            actual.append((entry["name"],float(dose),float(obs/t["fit_byte_count"]),float(mixed/t["fit_byte_count"])))
        return c,actual

    guard=1e-6
    thresholds={}
    def scalar(its):
        return (sum(x[1] for x in its)/len(its))**.5
    for role,(theta,_,_) in unconstrained.items():
        if actual(theta,1.)[1][1][2]<=guard:
            bound=1.
        else:
            lo,hi=0.,1.
            for _ in range(18):
                mid=(lo+hi)/2
                if actual(theta,mid)[1][1][2]<=guard:lo=mid
                else:hi=mid
            bound=lo
        thresholds[role]=(bound,scalar(actual(theta,bound)[1]))
    matched=min(DOSE,*(x[1] for x in thresholds.values()))
    if matched<.01:
        raise ValueError("Cannot match meaningful probability RMS under the fixed held-EWT training guard")
    centers={}; train={}
    for role,(theta,calls,objective) in unconstrained.items():
        lo,hi=0.,thresholds[role][0]
        for _ in range(18):
            mid=(lo+hi)/2
            if scalar(actual(theta,mid)[1])<matched:lo=mid
            else:hi=mid
        choice=min((lo,hi),key=lambda u:abs(scalar(actual(theta,u)[1])-matched))
        C,measure=actual(theta,choice)
        if abs(scalar(measure)-matched)>.02*matched:
            raise ValueError("Physical codebook amplitudes could not be equalized to 2 percent")
        centers[role]=C.cpu().contiguous()
        train[role]={"max_train_guard_scale":thresholds[role][0],"unmatched_safe_rms":thresholds[role][1],
                     "accepted_scale":choice,"actual_old_prob_centered_logit_rms":scalar(measure),
                     "solver_calls":calls,"solver_objective":objective,
                     "domains":{k:{"rms":v**.5,"observed_nll_nats_per_byte":obs,"mixed_nll_nats_per_byte":mix}for k,v,obs,mix in measure}}
    return centers,train,matched


def build(p,device):
    receipt=ROOT/"construction.json"
    if receipt.exists():
        r=base.read(receipt)
        verify(LOCK,r["protocol_sha256"])
        return r["models"]
    old=Path(p["models"][OLD]["path"])
    x,basis,data,calls=collect(p,device)
    fitted,diagnostics,dose=solve(x,basis,data)
    base.seal(ROOT/"calibration.json",{"protocol_sha256":sha(LOCK),"student_body_calls":calls,
             "teacher_body_calls":0,"backward_calls":0,
             "fit_native_positions":{d:len(t["H"]) for d,t in data.items()},
             "fit_original_bytes":{d:t["fit_byte_count"] for d,t in data.items()},
             "fit_actual_target_hits":{d:int(t["selected"].sum()) for d,t in data.items()},
             "physical_dose_rms_target":dose,"candidates":diagnostics})
    parent=p["models"][OLD]
    keep={k:v for k,v in parent["files"].items() if k!=packed.SIDE}
    models={}
    for role,C in fitted.items():
        folder=WORK/role
        folder.mkdir(parents=True,exist_ok=True)
        for k,h in keep.items():
            if not (folder/k).exists(): (folder/k).hardlink_to(old/k)
            verify(folder/k,h)
        raw={n:T.cpu().contiguous() for n,T in x.items() if n!="positive_and_mean"}
        save_file(raw|{"positive_and_mean":C},folder/packed.SIDE)
        new=load_file(folder/packed.SIDE)
        if not torch.equal(new["positive_and_mean"],C) or any(not torch.equal(new[k],t)for k,t in raw.items()):
            raise ValueError("Only the equal-size restored BF16 prototype values may change")
        if (old/packed.SIDE).stat().st_size!=(folder/packed.SIDE).stat().st_size or parent["bytes"]!=p["frozen_byte_budget"]:
            raise ValueError("Physical same-byte archived capacity differs")
        m={"parameters":parent["parameters"],"bytes":parent["bytes"],"role":role,
           "support_sha256":parent["support_sha256"],"files":keep|{packed.SIDE:sha(folder/packed.SIDE)}}
        base.seal(folder/packed.MANIFEST,m)
        models[role]=m|{"path":str(folder),"manifest_sha256":sha(folder/packed.MANIFEST)}
    base.seal(receipt,{"protocol_sha256":sha(LOCK),"calibration_sha256":sha(ROOT/"calibration.json"),"models":models})
    print("New actual signed codebook prototype values",sha(receipt),diagnostics,flush=True)
    return models


def summarize(p,raw):
    rng=np.random.default_rng(20261229)
    reports={}
    labels=("actively_coded","uncoded_scope","out_of_scope_exact","out_of_scope_other")
    for d,items in p["docs"].items():
        ids=[t["id"] for t in items]
        bs=np.array([t["bytes"]for t in items])
        choose=rng.integers(0,len(bs),(10000,len(bs)))
        den=log(2)*bs[choose].sum(1)
        masses={}; attr={}
        for name in ROLES:
            rows=raw[name][d]
            if [x["id"]for x in rows]!=ids or [x["bytes"] for x in rows]!=bs.tolist():
                raise ValueError("Real-BPB native same-source text coordinates changed")
            masses[name]=np.array([x["nll"] for x in rows])
            if name=="native49k": continue
            attr[name]={}
            for key,label in zip(transfer.scriptwise.TARGET_GROUPS,labels,strict=True):
                elems=[x["same_id_target_groups"][key] for x in rows]
                attr[name][label]={"count":sum(x["count"]for x in elems),"nll":sum(x["nll"] for x in elems)}
        for lab in labels:
            if len({k[lab]["count"]for k in attr.values()})!=1:
                raise ValueError("True native paired token labels changed")
        pairs={}
        for role in ARMS:
            pairs[role]={}
            for ref in ROLES:
                if ref==role: continue
                q=masses[role]-masses[ref]
                pairs[role][ref]={"delta_bpb":float(q.sum()/(log(2)*bs.sum())),
                                    "paired_ci95":np.quantile(q[choose].sum(1)/den,[.025,.975]).tolist()}
        reports[d]={"docs":len(ids),"bpb":{k:float(v.sum()/(log(2)*bs.sum()))for k,v in masses.items()},
                    "paired":pairs,"target_groups":attr}
    base.seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"construction_sha256":sha(ROOT/"construction.json"),
              "raw_sha256":sha(ROOT/"per_document.json"),"native_eval_forwards":len(ROLES)*sum(map(len,p["docs"].values())),"domains":reports})
    print("Actual coupled shared-prototype outcome",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(gpu):
    p=freeze()
    device=f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        families=p["models"]|build(p,device)
        docs=transfer.rate.encodings({"models":families,"docs":p["docs"]})
        folder=Path(families[OLD]["path"])
        U=np.concatenate(dual.support(folder,dual.GROUPED))
        coded=broad.unpack(load_file(folder/packed.SIDE)["rows"]).numpy()!=0
        e,_,_=odds.parent.demux(folder)
        labels=np.full(broad.V,3,dtype=np.uint8)
        labels[e]=2;labels[U[~coded]]=1;labels[U[coded]]=0
        results={}
        for role in ROLES:
            x=families[role]; f=Path(x["path"])
            if role in (*ARMS,OLD):
                verify(f/packed.MANIFEST,x["manifest_sha256"]); model=packed.load_compact(f,device)
            elif role==DUAL:
                verify(f/dual.MANIFEST,x["manifest_sha256"]); model=dual.load_bucket(f,device)
            elif role=="c4_matched":
                verify(f/"wordstart_internal_mixing.json",x["manifest_sha256"]); model=broad.mix.load_head(f,device)
            else:
                verify(f/"model.safetensors",x["model_sha256"]); model=load_checkpoint(f,device)
            route="native49k" if role=="native49k" else "teacher"
            results[role]=transfer.scriptwise.score(model,route,docs,x.get("boundary_id",151643),labels,device)
            del model
            print("Native exact competition role scored",role,flush=True)
        base.seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"actual":results})
        summarize(p,results)


@torch.inference_mode()
def probe(gpu):
    p=base.read(LOCK); c=base.read(ROOT/"construction.json"); verify(LOCK,c["protocol_sha256"])
    folder=Path(c["models"][EXACT]["path"])
    verify(folder/packed.MANIFEST,c["models"][EXACT]["manifest_sha256"])
    dev=f"cuda:{gpu}"
    items=[]
    with odds.parent.lease(gpu):
        model=packed.load_compact(folder,dev)
        old=packed.load_compact(Path(p["models"][OLD]["path"]),dev)
        tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        ref=AutoTokenizer.from_pretrained(base.SOURCE,local_files_only=True)
        target=model.lm_head.target
        mask=torch.ones(broad.V,dtype=torch.bool,device=dev)
        mask[target]=False
        for d,docs in p["docs"].items():
            text=docs[0]["text"][:128]
            ids=tok(text,return_tensors="pt",add_special_tokens=False).input_ids.to(dev)
            assert ids[0].tolist()==ref(text,add_special_tokens=False).input_ids
            assert torch.equal(model.get_input_embeddings()(ids),old.get_input_embeddings()(ids))
            answer=model(ids,use_cache=True); before=old(ids,use_cache=False)
            assert torch.equal(answer.logits[...,mask],before.logits[...,mask])
            first=answer.logits[:,-1:].argmax(-1)
            second=model(first,past_key_values=answer.past_key_values,use_cache=True)
            full=model(torch.cat((ids,first),1),use_cache=False).logits[:,-1,:]
            gen=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=2,do_sample=False)[0,ids.size(1):].tolist()
            assert gen and gen==[int(first),int(second.logits.argmax())][:len(gen)] and second.logits.shape==(1,1,broad.V)
            items.append({"locale":d,"input_ids":ids[0].tolist(),"cache_shape":list(second.logits.shape),"native_generated":gen,
                          "old_input_and_out_of_scope_BF16_bits_preserved":True,"cache_full_same_top1":bool(second.logits.argmax()==full.argmax()),
                          "cache_full_diff_max":float((second.logits[:,0].float()-full.float()).abs().max()),
                          "maximum_scope_logmass_delta":float((torch.logsumexp(answer.logits[...,target].float(),-1)-
                                                               torch.logsumexp(before.logits[...,target].float(),-1)).abs().max())})
    base.seal(ROOT/"native_probe.json",{"construction_sha256":sha(ROOT/"construction.json"),"checks":items})
    print("Exact native cached equality and original namespace checked",sha(ROOT/"native_probe.json"),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","run","probe"))
    a.add_argument("--gpu",type=int,default=5)
    opts=a.parse_args()
    torch.set_num_threads(6)
    {"freeze":freeze,"run":lambda:run(opts.gpu),"probe":lambda:probe(opts.gpu)}[opts.stage]()
