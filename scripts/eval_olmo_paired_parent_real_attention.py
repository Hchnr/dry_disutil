"""Test equally sized rotary swaps using actual frozen OLMo attention replay."""

import argparse
import csv
import gc
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

import eval_olmo_paired_parent_crossplane as white
import eval_olmo_paired_parent_rope_exchange as inherited
import eval_olmo_vocab_paired_parent as source
from drydistill.eval_run import save
from drydistill.eval_data import read_jsonl
from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from eval_olmo_vocab_tail_sides import host, old_c4_hosts_and_texts
from query_layered_frontier import policy

REPORT = source.ROOT/"real_attention_swap"
WORK = source.WORK/"real_attention_swap"
LOCK, RECEIPT = REPORT/"protocol.json", REPORT/"construction.json"
NAME, SALT, SEED = "rank384_real_attention", "olmo3-empirical-conditional-rotary-v1", 2026121999
TRAIN = Path("data/eval/wiki_train.jsonl")
CALIB = inherited.RAW
EVAL = inherited.source.PRIOR_WORK.parent/"qwen15b_vocab_causal_paths/validation07.gz"
C4_BASE = Path("data/query_c4_host_holdout/manifest.json")
WIKI_BASE = Path("data/eval/manifest.json")
TOKENS, QUERY_COUNT, OPTIONS, LIMIT, TEST_DOCS = 256,16,8,198,96


def digest_text(s):
    return hashlib.sha256(s.strip().encode()).hexdigest()


def hash_order(s):
    return hashlib.sha256(f"{SALT}/{s}".encode()).digest()


def blocked():
    hosts, hashes, pins=old_c4_hosts_and_texts()
    important=[white.LOCK,inherited.LOCK,source.LOCK]
    files=important+sorted(source.ROOT.parent.glob("**/plan.json"))
    for path in dict.fromkeys(files):
        if REPORT in path.parents:
            continue
        before=(len(hosts),len(hashes))
        inherited.find_seen(source.read(path),hosts,hashes)
        if before!=(len(hosts),len(hashes)) or path in important:
            pins[str(path)]=source.digest(path)
    return hosts,hashes,pins


def web_rows(path,role,tok,hosts,hashes,k,length):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        ordered=sorted(enumerate(map(json.loads,stream)),key=lambda r:hash_order(f"{role}/{r[0]}"))
    records=[]
    for index,row in ordered:
        domain=host(row)
        text=digest_text(row["text"])
        if not domain or domain in hosts or text in hashes:
            continue
        ids=tok.encode(row["text"],add_special_tokens=False).ids[:length]
        if len(ids)<min(length,1024):
            continue
        hosts.add(domain)
        hashes.add(text)
        records.append({"id":f"{role}-{index:06d}","host":domain,"text_sha256":text,
                        "source_row":index,"ids":ids})
        if len(records)==k:
            return records
    raise ValueError("Insufficient disjoint weight-evaluation C4 documents")


def wiki_rows(tok,hashes):
    data=list(read_jsonl(TRAIN))
    out=[]
    for row in sorted(data,key=lambda r:hash_order(f"wiki/{r['id']}")):
        mark=digest_text(row["text"])
        ids=tok.encode(row["text"],add_special_tokens=False).ids[:TOKENS]
        if mark in hashes or len(ids)!=TOKENS:
            continue
        hashes.add(mark)
        out.append({"id":row["id"],"text_sha256":mark,"ids":ids})
        if len(out)==4:
            return out
    raise ValueError("Insufficient disjoint official WikiText training articles")


def overlap_veto(calibration,new_eval,tok):
    old_records=[]
    for folder,name in (("data/eval","wiki_test"),("data/eval","wiki_validation"),
                        ("data/compression_cross_domain","wiki_c4_validation"),
                        ("data/query_frontier_confirmation","wiki_c4_confirmation"),
                        ("data/query_c4_host_holdout","wiki_c4_confirmation"),
                        ("data/olmo3_reserved_c4_hosts","wiki_c4_confirmation"),
                        ("data/pg19","wiki_pg19_test")):
        old_records.extend(read_jsonl(Path(folder)/f"{name}.jsonl"))
    for path,key in ((source.LOCK,"c4"),(inherited.LOCK,"fresh_c4"),(white.LOCK,"fresh_c4")):
        old_records.extend(source.read(path)[key]["records"])
    # Compare all 48-token substrings using their Python tuple equality.
    needles={}
    for doc in calibration:
        ids=doc["ids"]
        for start in range(len(ids)-47):
            s=tuple(ids[start:start+48])
            needles.setdefault(s,set()).add(doc["id"])
    # Restrict the exact substring indexing to starts that could match.
    starts={t[0] for t in needles}
    print("overlap audit",len(old_records),"existing docs",len(new_eval),"new docs",len(needles),"training spans",flush=True)
    def fast_detect(rows,allowed_self=False):
        for other in rows:
            ids=other.get("ids")
            if ids is None:
                ids=tok.encode(other["text"],add_special_tokens=False).ids
            for k,token in enumerate(ids[:-47]):
                if token in starts:
                    found=needles.get(tuple(ids[k:k+48]))
                    if found and (not allowed_self or found!={other["id"]}):
                        raise ValueError(f"Unplanned 48-token overlap with {other['id']}: {found}")
    fast_detect(old_records)
    fast_detect(new_eval)
    fast_detect(calibration,True)
    return len(old_records)


def freeze():
    if LOCK.exists():
        plan=source.read(LOCK)
        for p,h in plan["pins"].items():
            source.verify(Path(p),h)
        return plan
    static=source.read(white.LOCK)
    source.verify(white.LOCK,source.read(white.REPORT/"quality.json")["protocol_sha256"])
    wiki=source.read(WIKI_BASE)["wiki_train"]
    source.verify(TRAIN,wiki["sha256"])
    source.verify(Path("data/eval/cache/wiki_train.parquet"),wiki["source_sha256"])
    c4=next(d for d in source.read(C4_BASE)["wiki_c4_confirmation"]["source_shards"] if d["filename"]==CALIB.name)
    source.verify(CALIB,c4["sha256"])
    hosts,hashes,pins=blocked()
    tok=Tokenizer.from_file(str(source.OUT/"tokenizer.json"))
    wk=wiki_rows(tok,hashes)
    web=web_rows(CALIB,"c4-activation-03",tok,hosts,hashes,4,TOKENS)
    calibration=[]
    for pool,ix in (("fit",(0,1)),("probe",(2,3))):
        for domain,rows in (("wiki_train",wk),("c4_validation",web)):
            for k in ix:
                calibration.append({**rows[k],"domain":domain,"pool":pool})
    new=web_rows(EVAL,"c4-activation-heldout-07",tok,hosts,hashes,TEST_DOCS,source.WINDOW)
    overlap_count=overlap_veto(calibration,new,tok)
    files=[Path(__file__),Path(white.__file__),Path(inherited.__file__),white.LOCK,white.REPORT/"selection.json",
           white.REPORT/"per_document.csv",white.REPORT/"quality.json",source.LOCK,source.RECEIPT,
           source.OUT/"tokenizer.json",source.TEACHER/"config.json",TRAIN,WIKI_BASE,C4_BASE,CALIB,EVAL]
    REPORT.mkdir(parents=True,exist_ok=True)
    return source.seal(LOCK,{
        "pins":pins|{str(p):source.digest(p) for p in files},"student_files":static["student_files"],
        "teacher_files":static["teacher_files"],"physical":{"teacher":7298011136,"rank384":6849500672,NAME:6849500672},
        "selected_ids":static["selected_ids"],"settings":{**static["settings"],"seed":SEED},
        "calibration":calibration,"wiki_train_source":wiki,"web_calibration_source":c4,
        "overlap_audit":{"exact_matched_length":48,"archived_records_checked":overlap_count,"matches":0},
        "fresh_c4":{"records":new},"previous_c4":static["fresh_c4"],"difficult_c4":static["difficult_c4"],
        "difficult_table":static["difficult_table"],"fit_budget":4*TOKENS,"probe_budget":4*TOKENS,
        "query_indexes":np.linspace(TOKENS//2,TOKENS-1,QUERY_COUNT,dtype=int).tolist(),
        "design":"Only use actual hidden states of the frozen rank384 student. Restore dense BF16 projection and "
                 "full RMS denominator on these same states; mask Q/K rows before native layered RoPE. At each "
                 "fixed query replay real full-causal score-square and KL(dense attention || masked attention). "
                 "Candidate per head is one complete 4-row swap, from at most eight smallest kept and eight "
                 "largest omitted isolated weight-only energies. Select one per head, only when both fit domains "
                 "have mean KL improvement greater than 1e-6; prioritize the smaller improvement, cap at 198. "
                 "Freeze exact list before probing. Admit one artifact only when both probe domain sums improve "
                 "and at least three of four probe prompts improve. The earlier static exact 198 swaps are "
                 "replayed on all the same hidden tensors. New C4 is untouched by selection or proxy decisions.",
    })


def energy_options(teacher,config,device):
    cfg=AutoConfig.from_pretrained(source.TEACHER,local_files_only=True)
    phases=policy(cfg,2048,device)
    J=torch.tensor([[0.,-1.],[1.,0.]],device=device,dtype=torch.float64)
    lag=-torch.arange(2048,device=device,dtype=torch.float64)
    weight=(2048+lag)/(2048*2049/2)
    answer=[]
    for i,mask in enumerate(white.all_masks(config)):
        q,k=[inherited.weighted_plane_gram(*pair) for pair in inherited.weight_pairs(teacher,i,device)]
        frequency,scale=phases[i]
        angle=lag[:,None]*frequency.double()[None,:]/2048
        c,s=angle.cos(),angle.sin()
        cc,cs,ss=[(weight@x)[None,:,None,None] for x in (c.square(),c*s,s.square())]
        jk=J@k
        energy=(q*(cc*k+cs*(jk+jk.mT)+ss*(jk@J.T))).sum((-1,-2))*(scale**4/128)
        mask=mask.to(device)
        kept=mask.view(2,32,2,64).all(0).all(1)
        missing=~mask.view(2,32,2,64).any(0).any(1)
        drop=torch.where(kept,energy,torch.inf).argsort(dim=1,stable=True)[:,:OPTIONS]
        restore=torch.where(missing,energy,-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:OPTIONS]
        valid=kept.gather(1,drop)[:,:,None]&missing.gather(1,restore)[:,None,:]
        answer.append((drop,restore,valid))
    return answer


def gathered_halves(x,planes):
    return x.gather(3,planes[:,None,None,:].expand(-1,x.shape[1],2,-1)).permute(0,3,1,2)


def intervention_delta(q,k,drop,restore):
    oldq,newq=(gathered_halves(q,i) for i in (drop,restore))
    oldk,newk=(gathered_halves(k,i) for i in (drop,restore))
    gone=oldq@oldk.transpose(-1,-2)
    gained=newq@newk.transpose(-1,-2)
    return ((gained[:,None]-gone[:,:,None])/(128**0.5))


def loss_delta(base,full,delta,mask):
    allowed=mask[None,None,None,:,:]
    b=base[:,None,None,:,:].masked_fill(~allowed,-torch.inf)
    f=full[:,None,None,:,:].masked_fill(~allowed,-torch.inf)
    probability=f.softmax(-1)
    kl=((b+delta).logsumexp(-1)-b.logsumexp(-1)-(probability*delta).sum(-1)).mean(-1)
    mse=((2*(base-full)[:,None,None,:,:]*delta+delta.square())*allowed).sum((-1,-2))/mask.sum()
    return torch.stack((kl,mse),dim=-1)


def replay_document(model,ids,mask_by,options,constants,positions,static):
    outputs={}
    hooks=[]
    allowed=(torch.arange(TOKENS,device=model.device)[None,:] <= positions[:,None])

    def capture(module,args,kwargs):
        layer=module.layer_idx
        hidden=kwargs["hidden_states"]
        qweight,qgain,kweight,kgain=constants[layer]
        q,k=(torch.nn.functional.linear(hidden,w).float() for w in (qweight,kweight))
        q,k=[(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*g).bfloat16()
             for x,g in ((q,qgain),(k,kgain))]
        def shape(x):
            return x.view(1,TOKENS,32,128).transpose(1,2)
        q,k=shape(q),shape(k)
        cos,sin=kwargs["position_embeddings"]
        q_full,k_full=apply_rotary_pos_emb(q,k,cos,sin)
        m=mask_by[layer]
        q_base,k_base=apply_rotary_pos_emb(q*m[0][None,:,None],k*m[1][None,:,None],cos,sin)
        fq,fk=q_full[0,:,positions].float(),k_full[0].float()
        bq,bk=q_base[0,:,positions].float(),k_base[0].float()
        full=(fq@fk.transpose(-1,-2))/(128**0.5)
        base=(bq@bk.transpose(-1,-2))/(128**0.5)
        qr,kr=fq.reshape(32,QUERY_COUNT,2,64),fk.reshape(32,TOKENS,2,64)
        drop,restore,valid=options[layer]
        change=intervention_delta(qr,kr,drop,restore)
        score=loss_delta(base,full,change,allowed).masked_fill(~valid[...,None],float("nan"))
        old_drop,old_restore,old_valid=static[layer]
        prior=loss_delta(base,full,intervention_delta(qr,kr,old_drop,old_restore),allowed)
        prior=prior[:,0,0,:].masked_fill(~old_valid[:,None],0)
        outputs[layer]=(score.cpu(),prior.cpu())

    with olmo_layer_rope(model):
        try:
            for layer in model.model.layers:
                hooks.append(layer.self_attn.register_forward_pre_hook(capture,with_kwargs=True))
            model.model(input_ids=ids,use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
    if set(outputs)!=set(range(32)):
        raise ValueError("Missed an original native hidden-state callback")
    return tuple(torch.stack(t) for t in zip(*(outputs[i] for i in range(32)),strict=True))


def choose(score,options,docs):
    domains=("wiki_train","c4_validation")
    fit=np.stack([score[[i for i,d in enumerate(docs) if d["domain"]==name],...,0].mean(0)
                  for name in domains])
    eligible=np.isfinite(fit).all(0)&(fit<-1e-6).all(0)
    choices=[]
    for layer,head in zip(*np.where(eligible.any(axis=(-1,-2))),strict=True):
        p=np.where(eligible[layer,head],(-fit[:,layer,head]).min(0),-np.inf)
        d,a=np.unravel_index(np.argmax(p),p.shape)
        drop,restore,_=options[layer]
        choices.append({"layer":int(layer),"head":int(head),"drop_slot":int(d),"restore_slot":int(a),
                        "drop":int(drop[head,d]),"restore":int(restore[head,a]),
                        "fit_mean_kl_delta":fit[:,layer,head,d,a].tolist(),"min_kl_reduction":float(p[d,a])})
    choices.sort(key=lambda p:(-p["min_kl_reduction"],p["layer"],p["head"],p["drop"],p["restore"]))
    return choices[:LIMIT],len(choices)


def effect(tensor,rows):
    return sum((tensor[:,x["layer"],x["head"],x["drop_slot"],x["restore_slot"]]
                 for x in rows),start=np.zeros((len(tensor),2)))


@torch.inference_mode()
def calibrate(device):
    plan=freeze()
    outcome=REPORT/"qualification.json"
    if outcome.exists():
        raise FileExistsError(outcome)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    inherited.must_verify(source.OUT,plan["student_files"])
    inherited.must_verify(source.TEACHER,plan["teacher_files"])
    config=source.read(source.OUT/"config.json")
    prior=source.read(white.REPORT/"selection.json")["selected"]
    teacher=Weights(source.TEACHER)
    options=energy_options(teacher,config,device)
    mask=[x.to(device) for x in white.all_masks(config)]
    constants=[]
    stat=[]
    for i in range(32):
        (q,qg),(k,kg)=inherited.weight_pairs(teacher,i,device)
        constants.append((q,qg.float(),k,kg.float()))
        a,b=torch.zeros((32,1),dtype=torch.long,device=device),torch.zeros((32,1),dtype=torch.long,device=device)
        valid=torch.zeros(32,dtype=torch.bool,device=device)
        for row in prior:
            if row["layer"]==i:
                h=row["head"]
                a[h],b[h],valid[h]=row["drop"],row["restore"],True
        stat.append((a,b,valid))
    model=load_paired_parent_vocab(source.OUT,device)
    if model.dtype!=torch.bfloat16 or sum(p.numel() for p in model.parameters())!=plan["physical"]["rank384"]:
        raise ValueError("Unexpected original calibration model")
    queries=torch.tensor(plan["query_indexes"],device=device)
    sessions={}
    for pool in ("fit","probe"):
        docs=[x for x in plan["calibration"] if x["pool"]==pool]
        measured,white_shifts=[],[]
        for doc in docs:
            ids=torch.tensor(doc["ids"],device=device)[None]
            a,b=replay_document(model,ids,mask,options,constants,queries,stat)
            measured.append(a)
            white_shifts.append(b)
            print(pool,doc["domain"],doc["id"],"static known KL delta",float(b[...,0].sum()),flush=True)
        m=torch.stack(measured)
        b=torch.stack(white_shifts)
        if pool=="fit":
            chosen,count=choose(m.numpy(),options,docs)
            source.seal(REPORT/"fit_selection.json",{
                "protocol_sha256":source.digest(LOCK),"ranked":chosen,"eligible_heads":count,"static_reference_count":len(prior)
            })
            print("frozen fit pairs",len(chosen),"eligible",count,flush=True)
        sessions[pool]={"docs":docs,"chosen":effect(m.numpy(),chosen),"static":b.sum((1,2)).numpy()}
        WORK.mkdir(parents=True,exist_ok=True)
        save_file({"candidate_kl_mse_delta":m,"static_kl_mse_delta":b},WORK/f"{pool}_attention.safetensors")
    del model,constants
    gc.collect()
    torch.cuda.empty_cache()
    probe=sessions["probe"]
    values=probe["chosen"][:,0]
    domain_n={"wiki_train":[0,1],"c4_validation":[2,3]}
    guard=bool(chosen and (values<0).sum()>=3 and all(values[i].mean()<0 for i in domain_n.values()))
    evidence={
        "protocol_sha256":source.digest(LOCK),"fit_selection_sha256":source.digest(REPORT/"fit_selection.json"),
        "admission":guard,"qualified_pair_count":len(chosen),"metrics_order":["sum_mean_per_head_KL_delta","sum_mean_per_head_logit_MSE_delta"],
        "pools":{k:{n: (v.tolist() if isinstance(v,np.ndarray) else [x["id"] for x in v]) for n,v in x.items()}
                 for k,x in sessions.items()},
        "raw_replay_sha256":{pool:source.digest(WORK/f"{pool}_attention.safetensors") for pool in sessions},
    }
    save(outcome,evidence)
    print("independent attention gate",guard,evidence["pools"],flush=True)
    return guard


def build(device):
    plan=freeze()
    x=source.read(REPORT/"qualification.json")
    source.verify(LOCK,x["protocol_sha256"])
    source.verify(REPORT/"fit_selection.json",x["fit_selection_sha256"])
    if not x["admission"]:
        raise ValueError("Frozen selection did not transfer across both held-out calibration domains")
    ranked=source.read(REPORT/"fit_selection.json")["ranked"]
    replay=lambda *_: (ranked,{"fit_selection_sha256":x["fit_selection_sha256"],"validation_sha256":source.digest(REPORT/"qualification.json")})
    # Same physical writer, never touch any original or static-comparison assets.
    with patch.multiple(white, REPORT=REPORT,WORK=WORK,LOCK=LOCK,RECEIPT=RECEIPT,NAME=NAME,SEED=SEED,
                        freeze=lambda:plan,evaluate_geometry=replay):
        white.build(device)


def score(role,device):
    with patch.multiple(white, REPORT=REPORT,WORK=WORK,LOCK=LOCK,RECEIPT=RECEIPT,NAME=NAME,SEED=SEED,
                        freeze=freeze):
        white.evaluate(role,device)


def report():
    plan=freeze()
    records={}
    for role in (NAME,"rank384","teacher"):
        rows=source.read(WORK/f"score_{role}.json")
        source.verify(LOCK,rows["protocol_sha256"])
        records[role]=rows["records"]
    with Path(plan["difficult_table"]).open() as f:
        difficult=list(csv.DictReader(f))
    with (white.REPORT/"per_document.csv").open() as f:
        previous=list(csv.DictReader(f))
    for role,column in (("teacher","teacher"),("rank384","paired_rank384")):
        records[role]["difficult_c4"]=[{"id":x["id"],"tokens":int(x["tokens"]),"nll":float(x[column])} for x in difficult]
        records[role]["previous_c4"]=[{"id":x["id"],"tokens":int(x["tokens"]),"nll":float(x["nll"])}
                                      for x in previous if x["role"]==role and x["cohort"]=="fresh_c4"]
    summary=[]
    for cohort in ("fresh_c4","previous_c4","difficult_c4"):
        for a,b in ((NAME,"rank384"),(NAME,"teacher"),("rank384","teacher")):
            row,_=source.result_row(cohort,a,b,records[a][cohort],records[b][cohort],np.random.default_rng(SEED),plan)
            summary.append(row)
            print(row,flush=True)
    source.table(REPORT/"summary.csv",summary)
    source.table(REPORT/"per_document.csv",[
        {"role":role,"cohort":cohort,**r} for role,groups in records.items() for cohort,rows in groups.items() for r in rows
    ])
    save(REPORT/"quality.json",{"protocol_sha256":source.digest(LOCK),"checkpoint_sha256":source.digest(RECEIPT),
                               "raw_sha256":{k:source.digest(WORK/f"score_{k}.json") for k in records},
                               "results":summary,"primary_superiority":summary[0]["upper"]<0})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","calibrate","build","score","report","all"))
    parser.add_argument("--role",choices=("rank384","teacher",NAME))
    parser.add_argument("--device",default="cuda:2")
    options=parser.parse_args()
    device=torch.device(options.device)
    if options.action=="freeze":
        freeze()
        print("frozen",source.digest(LOCK),flush=True)
    elif options.action=="calibrate":
        calibrate(device)
    elif options.action=="build":
        build(device)
    elif options.action=="score":
        if not options.role:
            parser.error("--role is required")
        score(options.role,device)
    elif options.action=="report":
        report()
    elif calibrate(device):
        build(device)
        for role in (NAME,"rank384","teacher"):
            score(role,device)
        report()
