"""Freeze exact anchor probabilities and adapt only compressed word-family members."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import log
from pathlib import Path
import unicodedata

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_wordstart_neighbor_coverage as coverage
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

odds, transfer, base, mix = coverage.odds, coverage.transfer, coverage.base, coverage.mix
ROOT = coverage.ROOT / "anchored_tails"
WORK = coverage.WORK / "anchored_tails"
LOCK = ROOT / "protocol.json"
FAMILY, HASH, ZERO = "anchored_lexical_tail", "anchored_stratified_tail", "anchored_zero"
ARMS = (FAMILY, HASH, ZERO)
OLD_EXCHANGE = "family_bidir_8192"
ROLES = ("teacher", "native49k", ZERO, OLD_EXCHANGE, transfer.C4_FIT, HASH, FAMILY)
VALID = mix.C / "c4-validation.00007-of-00008.json.gz"
ZH = mix.C / "zh_gsd-ud-test.conllu"
AR = mix.C / "ar_padt-ud-train.conllu"
PIN = {VALID: "0bf87534c7050091c60466df50f174c3147d052ec7dc645da9574c902445beaf",
       ZH: "ff01a3d01d62b623756396085e78bdaeefb7c2b7935a890dde5b18e92712d54f",
       AR: "f0b56962b340f5325bb5d293f47717522e706112c19029e82c225355c6d65e85"}
MATRIX, MANIFEST = odds.MATRIX, "anchored_tails.json"
RANK, V = odds.RANK, odds.V


def geometry(path, role):
    A, B, owner = odds.partition(path, odds.NEIGHBOR)
    eligible = np.bincount(owner, minlength=len(A)) >= 2
    leaves = B[eligible[owner]].copy()
    groups = np.unique(owner[eligible[owner]], return_inverse=True)[1].astype("<i8")
    if role == HASH:
        vocab = base.read(path/"tokenizer.json")["model"]["vocab"]
        support = set(leaves.tolist())
        source = {i: base.payload(s)[1:] for s,i in vocab.items() if i in support}
        strata = defaultdict(list)
        for index, i in enumerate(leaves):
            b = source[i]
            shape = 0 if b.islower() else 1 if b.isupper() else 2
            strata[(i//8192, len(b)//3, shape)].append(index)
        mapped = leaves.copy()
        for indices in strata.values():
            ordered = sorted(indices, key=lambda j: sha256(f"anchor-frozen-tail-strata-v1/{leaves[j]}".encode()).digest())
            mapped[ordered] = leaves[np.roll(ordered, len(ordered)//2)]
        leaves = mapped
    if len(np.unique(leaves)) != len(leaves):
        raise ValueError("A compressed word-start was assigned to more than one fixed family")
    return A[eligible], leaves, groups


def guard_rows(locale):
    if locale == "ewt":
        return odds.english_rows()
    if locale == "zh":
        lines = [l.removeprefix("# text = ") for l in ZH.read_text().splitlines() if l.startswith("# text = ")]
        return [{"id": f"UD-Chinese-GSD/r2.17/test/{i:04d}", "text": "\n".join(lines[i:i+6])}
                for i in range(0,len(lines)-5,6)]
    articles = defaultdict(list)
    key = None
    for line in AR.read_text().splitlines():
        if line.startswith("# newdoc id = "):
            key = line.removeprefix("# newdoc id = ")
        elif line.startswith("# text = ") and key is not None:
            articles[key].append(line.removeprefix("# text = "))
    return [{"id": f"UD-Arabic-PADT/r2.17/train/{j}/{i:04d}", "text": "\n".join(lines[i:i+5])}
            for j,lines in articles.items() for i in range(0,len(lines)-4,5)]


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for name,digest in p["source_sha256"].items():
            path = Path(name)
            if sha(path) != digest and path.name == "protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path = path.with_name("nondeterministic_protocol.json")
            verify(path,digest)
        return p
    old = coverage.freeze()
    prev = base.read(coverage.ROOT/"construction.json")
    verify(coverage.LOCK,prev["protocol_sha256"])
    for f,d in PIN.items():
        verify(f,d)
    prior = Path(old["baseline_models"]["same_state_prior"]["path"])
    g = {role: geometry(prior,role) for role in ARMS}
    if not np.array_equal(np.sort(g[FAMILY][1]),np.sort(g[HASH][1])) or not np.array_equal(g[FAMILY][2],g[HASH][2]):
        raise ValueError("True/static-hash contrast has changed controlled support")
    sources = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    old_rows = [r for f in sources for r in mix.old.prior_rows(base.read(f))]
    old_rows += [json.loads(l) for f in transfer.OLD_C4 for l in f.read_text().splitlines()]
    old_ids = {r["id"] for r in old_rows}
    known = set()
    for r in old_rows:
        known.update(transfer.fingerprints(r["text"]))
    known_lines = {mix.ascii_cal.selection_identity(x) for r in old_rows for x in r["text"].splitlines() if len(x)>=48}
    hosts = {r["canonical_host"] for r in old_rows if r.get("canonical_host")}
    hosts.update(r["canonical_hostname"] for f in transfer.PROVENANCE for r in base.read(f))
    for folder,section,source in (("compression_cross_domain","wiki_c4_validation",transfer.C4),
                                  ("query_frontier_confirmation","wiki_c4_confirmation",transfer.C4_SECOND)):
        found,_ = transfer.previous_hosts(transfer.DATA/folder,section,source)
        hosts.update(found)
    n_old_hosts = len(hosts)
    _,_,_,_,qa,sa = base.vocabularies()
    special = qa.keys()|sa.keys()
    def valid(text):
        return (len(text.encode())>=128 and unicodedata.normalize("NFC",text)==text and
                not any(key in text for key in special) and known.isdisjoint(transfer.fingerprints(text)))
    docs = {"c4":[]}
    for _,i,host,raw,url in transfer.ranked_rows(VALID,"frozen-anchor-c4"):
        text = raw.encode()[:base.BYTE_CAP].decode(errors="ignore")
        if host in hosts or not valid(text):
            continue
        docs["c4"].append({"id":f"official-c4-en-validation-00007/{i}","canonical_host":host,
                           "text":text,"bytes":len(text.encode()),"url":url})
        hosts.add(host); known.update(transfer.fingerprints(text))
        if len(docs["c4"])==160:
            break
    if len(docs["c4"])!=160:
        raise ValueError("Need 160 never-used official C4 validation hosts")
    for d,n in (("ewt",48),("zh",24),("ar",24)):
        docs[d]=[]
        key=lambda row:sha256(f"frozen-anchor-language-v1/{d}/{row['id']}".encode()).digest()
        for r in sorted(guard_rows(d),key=key):
            text=r["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            if r["id"] in old_ids or not valid(text):
                continue
            if d in ("zh","ar") and any(mix.ascii_cal.selection_identity(l) in known_lines for l in text.splitlines() if len(l)>=48):
                continue
            docs[d].append({"id":r["id"],"text":text,"bytes":len(text.encode())})
            known.update(transfer.fingerprints(text))
            if len(docs[d])==n:
                break
        if len(docs[d])!=n:
            raise ValueError(f"Need exact fresh cohort of {n} for {d}")
    tail=set(g[FAMILY][1].tolist())
    targets=[i for row in old["train"]["fit_extended"] for i in row["native_ids"] if i in tail]
    files=(Path(__file__),Path(coverage.__file__),Path(odds.__file__),Path(transfer.__file__),
           Path(odds.paired.__file__),Path(transfer.scriptwise.__file__),coverage.ROOT/"construction.json",
           *PIN,odds.ENGLISH,*sources,*transfer.OLD_C4,*transfer.PROVENANCE)
    p={"source_sha256":{str(f):sha(f) for f in files},"docs":docs,"prior_C4_hosts":n_old_hosts,
       "prior_text_rows":len(old_rows),"comparison_byte_cap":old["physical_weight_byte_cap"],
       "baseline_models":old["baseline_models"]|{OLD_EXCHANGE:prev["models"][coverage.LARGE]},
       "train_archived":old["train"],"target_counts_premodel":{"fit_tail_tokens":len(targets),"distinct_fit_tail_ids":len(set(targets))},
       "partitions":{r:odds.partition_sha(geo) for r,geo in g.items()},"support":{"families":len(g[FAMILY][0]),
       "tail_rows":len(g[FAMILY][1]),"reassigned_control_rows":int(np.sum(g[FAMILY][1]!=g[HASH][1]))},
       "roles":ROLES,"fixed_prior_dose":old["previous_paired_BF16_dose"],
       "design":"Reuse existing 8192 official C4 train positions and 1024 separate archived C4 train dose positions. "
                "Select only original lexical stems with >=2 compressed children. Both fits use identical fixed child-ID support, "
                "same group size multiset, same exact anchors held unchanged, shuffled role cyclically assigns leaves within "
                "native-ID, byte-length, capitalization strata. Prior 16D state and 16D leaf features only. Frozen learned "
                "16x16 BF16 odds correction restores EACH TAIL-ONLY GROUP logsumexp; no write to exact anchors or other IDs. "
                "Teachers guide conditional child distributions with per-group mass weights at 75%, empirical target at 25%. "
                "One convex fit per role at .012 ridge and coefficient box ±.40. Require >=32 real selected tails. Match actual "
                "probability-weighted centered RMS on untouched train dose pages to min(previous .091, natural RMS lexical, "
                "natural RMS hash). No amplification, minimum .015, relative difference <=2%.",
       "gates":"C4 lexical-minus-hash and lexical-minus-zero paired upper <=0. Close native49k only if paired upper<=0. "
               "EWT/zh/ar guard must be <=+.01 BPB versus same physical zero. Actual selected tail differences are reported."}
    if len(targets)<32:
        raise ValueError("Insufficient genuine conditional compressed targets under frozen physical support")
    ROOT.mkdir(parents=True,exist_ok=True)
    base.seal(LOCK,p)
    print("Anchored tails locked",sha(LOCK),p["support"],p["target_counts_premodel"],{k:len(v) for k,v in docs.items()},flush=True)
    return base.read(LOCK)


def actual_tails(Z, leaves_group, delta, count, original=None):
    old=odds.group_lse(Z,leaves_group,count) if original is None else original
    temp=Z+delta
    correction=odds.group_lse(temp,leaves_group,count)-old
    return (temp-correction.index_select(-1,leaves_group)).bfloat16()


def fixed_features(head, selected, device):
    A,B,owner=[torch.from_numpy(x).to(device) for x in selected]
    mapping=torch.full((V,),-1,dtype=torch.long,device=device)
    mapping[head.target_ids]=torch.arange(len(head.target_ids),device=device)
    if (mapping[B]<0).any():
        raise ValueError("A tail-only group includes nonprior compressed wordstart")
    return A,B,owner,head.derived_BF16_projection_of_target_rows[mapping[B]].float().contiguous()


class AnchoredTailHead(nn.Module):
    def __init__(self,prior,data,K):
        super().__init__()
        self.prior=prior
        self.K=nn.Parameter(K,requires_grad=False)
        for name,buf in zip(("anchors","leaves","owner","features"),data,strict=True):
            self.register_buffer(name,buf,persistent=False)
        self.n_groups=len(self.anchors)

    @property
    def weight(self):
        return self.prior.weight

    def forward(self,h):
        output=self.prior(h)
        X=F.linear(h,self.prior.state_analysis.T).float()
        raw=output.index_select(-1,self.leaves).float()
        moved=actual_tails(raw,self.owner,(X@self.K.float())@self.features.T,self.n_groups)
        return output.index_copy_(-1,self.leaves,moved)


def load_anchored(path,device):
    path=Path(path)
    p=base.read(path/MANIFEST)
    for f,d in p["files"].items():
        verify(path/f,d)
    model=odds.paired.load_adapter(path,device)
    with safe_open(path/MATRIX,framework="pt") as f:
        K=f.get_tensor("K")
        role=ARMS[int(f.metadata()["mode"])]
    geom=geometry(path,role)
    if odds.partition_sha(geom)!=p["partition_sha256"] or K.shape!=(RANK,RANK) or K.dtype!=torch.bfloat16:
        raise ValueError("Mode, fixed tail geometry or physical matrix changed")
    model.set_output_embeddings(AnchoredTailHead(model.lm_head,fixed_features(model.lm_head,geom,device),K.to(device)))
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight or sum(q.numel() for q in model.parameters())!=p["parameters"]:
        raise ValueError("Deployment did not preserve real tied parameter count")
    return model.eval()


def fit_role(Z,T,X,labels,common,geo):
    A,B,owner,features=geo
    selection=torch.searchsorted(common,B)
    source=Z[:,selection].double()
    reference=T[:,selection]
    group_mass=odds.group_lse(reference,owner,len(A))
    conditional=(reference-group_mass.index_select(-1,owner)).exp()
    w=(.75*group_mass.softmax(-1)/len(X)).double()
    goal=conditional.double()*w.index_select(-1,owner)
    back=torch.full((V,),-1,dtype=torch.long,device=X.device)
    back[B]=torch.arange(len(B),device=X.device)
    target=back[labels]
    real=target>=0
    hits=int(real.sum())
    if hits<32:
        raise ValueError("Covariates must contain the frozen minimum genuine W goals")
    goal[real,target[real]]+=.25/hits
    w[real,owner[target[real]]]+=.25/hits
    u=X.square().mean(0).sqrt().clamp_min(.05)
    v=features.square().mean(0).sqrt().clamp_min(.05)
    L=(X/u).double(); R=(features/v).double()
    ref_term=L.T@(goal@R)
    intercept=(goal*source).sum()

    def loss(raw):
        C=torch.as_tensor(raw,device=L.device).view(RANK,RANK)
        updated=source+(L@C)@R.T
        lse=odds.group_lse(updated,owner,len(A))
        q=(updated-lse.index_select(-1,owner)).exp()
        val=(lse*w).sum()-intercept-(ref_term*C).sum()+mix.RIDGE*.5*C.square().sum()
        grad=L.T@((q*w.index_select(-1,owner))@R)-ref_term+mix.RIDGE*C
        return float(val),grad.flatten().cpu().numpy()

    origin=np.zeros(RANK**2)
    fit=minimize(loss,origin,jac=True,method="L-BFGS-B",bounds=[(-.4,.4)]*RANK**2,
                 options={"maxiter":100,"ftol":1e-10,"gtol":5e-6})
    if not fit.success:
        raise ValueError(f"Fixed-anchor conditional optimization did not converge: {fit.message}")
    matrix=torch.tensor(fit.x,dtype=torch.float32,device=X.device).view(RANK,RANK)/u[:,None]/v[None,:]
    return matrix,{"actual_supported_target_positions":hits,"fit_cross_entropy_zero":loss(origin)[0],
                   "fit_regularized_cross_entropy":float(fit.fun),"objective_calls":fit.nfev}


def dose_fn(Z,X,common,geo):
    A,B,owner,features=geo
    z=Z[:,torch.searchsorted(common,B)]
    prob=z.softmax(-1)
    old=odds.group_lse(z,owner,len(A))
    def measure(K):
        changed=actual_tails(z,owner,(X@K.bfloat16().float())@features.T,len(A),old)
        d=changed.float()-z
        expectation=(prob*d).sum(-1)
        return float(((prob*d.square()).sum(-1)-expectation.square()).mean().clamp_min(0).sqrt())
    return measure


def train(p,device):
    prior=Path(p["baseline_models"]["same_state_prior"]["path"])
    model=odds.paired.load_adapter(prior,device)
    geo={role:fixed_features(model.lm_head,geometry(prior,role),device) for role in (FAMILY,HASH)}
    common=geo[FAMILY][1].sort().values
    items=p["train_archived"]["fit_extended"]+p["train_archived"]["dose"]
    H=[]
    for r in items:
        ids=torch.tensor([[151643,*r["native_ids"][:-1]]],device=device)
        H.append(model.model(ids,use_cache=False).last_hidden_state[0])
    H=torch.cat(H)
    y=torch.tensor([i for r in items for i in r["native_ids"]],device=device)
    if H.shape!=(9216,odds.paired.D) or y.shape!=(9216,):
        raise ValueError("Exact archived fit + dose calculation must reuse 8192+1024 states")
    X=F.linear(H,model.lm_head.state_analysis.T).float()
    Z=torch.cat([model.lm_head(h).index_select(-1,common).float() for h in H.split(64)])
    src=Path(p["baseline_models"]["teacher"]["path"])/"model.safetensors"
    verify(src,p["baseline_models"]["teacher"]["model_sha256"])
    weight=load_file(src)[base.EMBED].to(device)[common]
    T=torch.cat([F.linear(h,weight).float() for h in H[:8192].split(64)])
    maps={}; data={}; funcs={}
    for role in (FAMILY,HASH):
        maps[role],data[role]=fit_role(Z[:8192],T,X[:8192],y[:8192],common,geo[role])
        funcs[role]=dose_fn(Z[8192:],X[8192:],common,geo[role])
        data[role]["unscaled_dose"]=funcs[role](maps[role])
    target=min(p["fixed_prior_dose"],*(a["unscaled_dose"] for a in data.values()))
    if target<.015:
        raise ValueError("Frozen norm-equivalence policy requires at least .015 nats before any holdout score")
    for role in (FAMILY,HASH):
        start,end=0.,1.
        for _ in range(18):
            mid=(start+end)/2
            if funcs[role](mid*maps[role])<target:
                start=mid
            else:
                end=mid
        scale=min((start,end,1.),key=lambda a:abs(funcs[role](a*maps[role])-target))
        maps[role]=(maps[role]*scale).bfloat16()
        actual=funcs[role](maps[role])
        if abs(actual-target)>.02*target:
            raise ValueError("Actual tail-only BF16 dose exceeded the frozen tolerance")
        data[role]|={"final_realized_dose":actual,"scale":scale}
        print("Actual constrained lexical-tail readout",role,data[role],flush=True)
    maps[ZERO]=torch.zeros((RANK,RANK),dtype=torch.bfloat16,device=device)
    base.seal(ROOT/"calibration.json",{"protocol_sha256":sha(LOCK),"matched_RMS_nats":target,"arms":data,
              "fit_positions":8192,"separate_matched_dose_positions":1024,"fresh_external_examples":0,
              "student_body_calls":len(items),"teacher_body_calls":0,"model_backward_calls":0})
    return {k:v.cpu().contiguous() for k,v in maps.items()}


def build(p,device):
    receipt=ROOT/"construction.json"
    if receipt.exists():
        r=base.read(receipt); verify(LOCK,r["protocol_sha256"]); return r["models"]
    matrices=train(p,device)
    src=p["baseline_models"][OLD_EXCHANGE]
    directory=Path(src["path"])
    files={f:h for f,h in src["files"].items() if f!=odds.MATRIX}
    out={}
    for i,role in enumerate(ARMS):
        path=WORK/role
        path.mkdir(parents=True,exist_ok=True)
        for f,d in files.items():
            if not (path/f).exists():
                (path/f).hardlink_to(directory/f)
            verify(path/f,d)
        save_file({"K":matrices[role]},path/MATRIX,metadata={"mode":str(i)})
        size=(path/MATRIX).stat().st_size
        if size!=(directory/odds.MATRIX).stat().st_size or src["bytes"]>p["comparison_byte_cap"]:
            raise ValueError("The anchored-tail serialized within-budget mode must match the prior exact bytes")
        if not torch.equal(matrices[role].view(torch.int16),load_file(path/MATRIX)["K"].view(torch.int16)):
            raise ValueError("Saved BF16 matrix changed")
        m={key:src[key] for key in ("parameters","bytes","size_delta_including_mode")}
        m|={"files":files|{MATRIX:sha(path/MATRIX)},"partition_sha256":p["partitions"][role]}
        base.seal(path/MANIFEST,m)
        out[role]=m|{"path":str(path),"manifest_sha256":sha(path/MANIFEST)}
    base.seal(receipt,{"protocol_sha256":sha(LOCK),"calibration_sha256":sha(ROOT/"calibration.json"),"models":out})
    return out


def report(p,raw):
    rng=np.random.default_rng(20261230)
    results={}
    groups=("unchanged_exact_anchors","selected_compressed_leaves","other_W","other")
    for domain,docs in p["docs"].items():
        bytes_=np.array([d["bytes"] for d in docs])
        ids=[d["id"] for d in docs]
        position=rng.integers(0,len(ids),(10000,len(ids)))
        denom=bytes_[position].sum(1)*log(2)
        total={}; diagnosis={}
        for model in ROLES:
            got=raw[model][domain]
            if [r["id"] for r in got]!=ids or [r["bytes"] for r in got]!=bytes_.tolist():
                raise ValueError("Paired native raw UTF-8 source divergence")
            total[model]=np.array([r["nll"] for r in got])
            if model!="native49k":
                diagnosis[model]={}
                for name,key in zip(groups,transfer.scriptwise.TARGET_GROUPS,strict=True):
                    rows=[q["same_id_target_groups"][key] for q in got]
                    diagnosis[model][name]={"nll":sum(q["nll"] for q in rows),"count":sum(q["count"] for q in rows)}
        comparisons={}
        for role in (FAMILY,HASH):
            comparisons[role]={}
            for reference in ROLES:
                if reference==role:
                    continue
                diff=total[role]-total[reference]
                comparisons[role][reference]={"delta_bpb":float(diff.sum()/(bytes_.sum()*log(2))),
                                             "paired95": np.quantile(diff[position].sum(1)/denom,[.025,.975]).tolist()}
        for key in groups:
            if len({r[key]["count"] for r in diagnosis.values()})!=1:
                raise ValueError("Same-ID target groups failed")
        results[domain]={"n_docs":len(ids),"bpb":{k:float(v.sum()/(bytes_.sum()*log(2))) for k,v in total.items()},
                         "target_groups":diagnosis,"paired":comparisons}
    base.seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"construction_sha256":sha(ROOT/"construction.json"),
              "per_document_sha256":sha(ROOT/"per_document.json"),"domains":results,
              "actual_independent_assessment_forwards":len(ROLES)*sum(len(d) for d in p["docs"].values())})
    print("Physical anchor-preserved tail result",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(gpu):
    p=freeze()
    device=f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        models=p["baseline_models"]|build(p,device)
        docs=transfer.rate.encodings({"models":models,"docs":p["docs"]})
        prior=Path(models["same_state_prior"]["path"])
        A,B,_=geometry(prior,FAMILY)
        exact,_,_=odds.parent.demux(prior)
        labels=np.full(V,3,dtype=np.uint8)
        labels[~exact]=np.where(mix.lex.decode(prior)<5,2,3)
        labels[A],labels[B]=0,1
        predictions={}
        for role in ROLES:
            a=models[role]; location=Path(a["path"])
            if role in ARMS:
                verify(location/MANIFEST,a["manifest_sha256"])
                model=load_anchored(location,device)
            elif role==OLD_EXCHANGE:
                verify(location/odds.MANIFEST,a["manifest_sha256"])
                model=odds.load_family(location,device)
            elif role==transfer.C4_FIT:
                verify(location/"wordstart_internal_mixing.json",a["manifest_sha256"])
                model=mix.load_head(location,device)
            else:
                verify(location/"model.safetensors",a["model_sha256"])
                model=load_checkpoint(location,device)
            route="native49k" if role=="native49k" else "teacher"
            predictions[role]=transfer.scriptwise.score(model,route,docs,a.get("boundary_id",151643),labels,device)
            del model
            print("Scored native real anchored outcome",role,flush=True)
        base.seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"actual":predictions})
        report(p,predictions)


@torch.inference_mode()
def probe(gpu):
    p=base.read(LOCK); receipt=base.read(ROOT/"construction.json")
    verify(LOCK,receipt["protocol_sha256"])
    device=f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        a=receipt["models"][FAMILY]
        path=Path(a["path"])
        verify(path/MANIFEST,a["manifest_sha256"])
        model=load_anchored(path,device)
        stock=odds.paired.load_adapter(Path(p["baseline_models"]["same_state_prior"]["path"]),device)
        same=load_anchored(Path(receipt["models"][ZERO]["path"]),device)
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        ref=AutoTokenizer.from_pretrained(base.SOURCE,local_files_only=True)
        head=model.lm_head
        outside=torch.ones(V,dtype=torch.bool,device=device)
        outside[head.leaves]=False
        report=[]
        for locale,rows in p["docs"].items():
            sample=rows[0]["text"][:110]
            x=tok(sample,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
            if x[0].tolist()!=ref(sample,add_special_tokens=False).input_ids:
                raise ValueError("Native tokenizer mapping changed")
            before=stock(x,use_cache=False)
            control=same(x,use_cache=False)
            updated=model(x,use_cache=True)
            assert torch.equal(before.logits,control.logits) and torch.equal(before.logits[...,outside],updated.logits[...,outside])
            picked=updated.logits[:,-1].argmax(-1,keepdim=True)
            new=model(picked,past_key_values=updated.past_key_values,use_cache=True)
            whole=model(torch.cat((x,picked),1),use_cache=False).logits[:,-1]
            seq=model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=2,do_sample=False)[0,x.size(1):].tolist()
            expected=[int(picked),int(new.logits.argmax())]
            if not seq or seq!=expected[:len(seq)] or new.logits.shape!=(1,1,V):
                raise ValueError("Ordinary independent native full-ID generation failed")
            oldz=torch.logsumexp(before.logits.float(),-1)
            newz=torch.logsumexp(updated.logits.float(),-1)
            old_group=odds.group_lse(before.logits[...,head.leaves].float(),head.owner,head.n_groups)
            new_group=odds.group_lse(updated.logits[...,head.leaves].float(),head.owner,head.n_groups)
            report.append({"locale":locale,"zero_equals_old_logit_bits":True,"exact_anchors_and_all_outside_unchanged_bits":True,
                           "true_max_anchor_logprob_delta_BF16":float((oldz-newz).abs().max()),
                           "max_tail_family_mass_delta_BF16":float((old_group-new_group).abs().max()),
                           "native_ids":x[0].tolist(),"generated_ids":seq,
                           "first_choice_same_cached_and_recomputed":bool(new.logits.argmax()==whole.argmax()),
                           "max_absolute_logit_diff_cached_and_recomputed":float((new.logits[:,0].float()-whole.float()).abs().max())})
    base.seal(ROOT/"native_probe.json",{"construction_sha256":sha(ROOT/"construction.json"),"checks":report})
    print("Physical reload with exact anchor audit",sha(ROOT/"native_probe.json"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","probe"))
    cli.add_argument("--gpu",type=int,default=5)
    a=cli.parse_args()
    torch.set_num_threads(6)
    {"freeze":freeze,"run":lambda:run(a.gpu),"probe":lambda:probe(a.gpu)}[a.stage]()
