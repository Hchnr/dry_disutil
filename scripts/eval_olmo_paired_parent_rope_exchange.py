"""Trade 128 dual-parent residual dimensions for 198 complete Q/K rotary planes."""

import argparse
import csv
import gc
import gzip
import hashlib
import json
from collections import defaultdict
from shutil import copyfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import AutoConfig

import audit_olmo_vocab_backbone_factorial as stored
import eval_olmo_vocab_paired_parent as source
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import host, old_c4_hosts_and_texts
from query_layered_frontier import policy
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights

REPORT = source.ROOT / "rope_plane_exchange"
WORK = source.WORK / "rope_plane_exchange"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "construction.json"
RAW = Path("data/query_c4_host_holdout/cache/c4-validation.00003-of-00008.json.gz")
NAMESPACE = "olmo3-two-parent-rope-exchange-v1"
OLD_RANK, NEW_RANK, PLANES, WIDTH, PHASE_LENGTH = 384, 256, 198, 4096, 2048
SEED, DOCS = 2026121997, 96
ROLES = ("teacher", "rank384", "rank256", "rank256_rope198")
BRANCHES = ROLES[-2:]
BASIS, COEFFICIENTS, EMBED = source.BASIS, source.COEFFICIENTS, source.EMBED


def find_seen(obj, hosts, hashes):
    if isinstance(obj, dict):
        for field in ("host","canonical_hostname"):
            if isinstance(obj.get(field),str):
                hosts.add(obj[field].lower().removeprefix("www."))
        for field in ("text_sha256","source_text_sha256"):
            if isinstance(obj.get(field),str):
                hashes.add(obj[field])
        for item in obj.values():
            if isinstance(item,(dict,list)):
                find_seen(item,hosts,hashes)
    elif isinstance(obj,list):
        for item in obj:
            if isinstance(item,(dict,list)):
                find_seen(item,hosts,hashes)


def fresh_c4(tokenizer):
    hosts, hashes, pins = old_c4_hosts_and_texts()
    for path in sorted(source.ROOT.parent.glob("**/plan.json")):
        if REPORT in path.parents:
            continue
        used = (len(hosts),len(hashes))
        find_seen(source.read(path),hosts,hashes)
        if used != (len(hosts),len(hashes)):
            pins[str(path)] = source.digest(path)
    source_count = len(hosts)
    with gzip.open(RAW, "rt", encoding="utf8") as f:
        records = list(enumerate(map(json.loads,f)))
    records.sort(key=lambda x: hashlib.sha256(f"{NAMESPACE}/{x[0]}".encode()).digest())
    selected=[]
    for i,row in records:
        domain = host(row)
        digest = hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or digest in hashes:
            continue
        ids = tokenizer.encode(row["text"],add_special_tokens=False).ids[:source.WINDOW]
        if len(ids)<1024:
            continue
        hosts.add(domain)
        hashes.add(digest)
        selected.append({"id":f"olmo-rope-exchange-03-{i:06d}","host":domain,"text_sha256":digest,"ids":ids})
        if len(selected)==DOCS:
            return {"records":selected,"excluded_hosts":source_count,"source_shard":str(RAW)},pins
    raise ValueError("Insufficient fixed disjoint C4 hosts")


def eligible(config):
    result={}
    for i in range(config["num_hidden_layers"]):
        live=torch.zeros((2,WIDTH),dtype=torch.bool)
        for j,side in enumerate(("q","k")):
            spec=config[PROJECTION_CONFIGS[side]][i]
            if spec["rank"]!=9 or not spec["diagonal"]:
                raise ValueError("Expected exactly eight RMS rows and one diagonal carrier")
            live[j,spec["keep"]]=True
        result[i]=~live.reshape(2,32,2,64).any(dim=(0,2))
    return result


def freeze():
    if LOCK.exists():
        plan=source.read(LOCK)
        for path,h in plan["pins"].items():
            source.verify(Path(path),h)
        return plan
    plan, receipt = source.read(source.LOCK), source.read(source.RECEIPT)
    source.verify(source.LOCK,receipt["plan_sha256"])
    utility=source.ROOT/"original_utility/quality_gate_decisions.json"
    if source.read(utility)["paired_parent_rank384"]["qualification"]!="pass":
        raise ValueError("The fixed source is expected to pass the original utility")
    config=source.read(source.OUT/"config.json")
    source.verify(source.OUT/"config.json",receipt["sha256"]["config.json"])
    native=source.read(stored.LOCK)
    if native["student_files"]!=receipt["sha256"]:
        raise ValueError("Difficult C4 reference was produced with different student assets")
    tokenizer_file=source.OUT/"tokenizer.json"
    if source.digest(tokenizer_file)!=source.digest(source.TEACHER/"tokenizer.json"):
        raise ValueError("Incompatible dense and compact tokenizer files")
    new,pins=fresh_c4(Tokenizer.from_file(str(tokenizer_file)))
    sizes={str(i):int(k.sum()) for i,k in eligible(config).items()}
    released=(OLD_RANK-NEW_RANK)*(WIDTH+len(plan["selected_ids"]))
    physical=receipt["parameters"]
    if sum(sizes.values())<PLANES or released!=PLANES*4*WIDTH or physical!=6849500672:
        raise ValueError("The rotary restoration no longer matches the physical factor budget")
    files=[Path(__file__),source.LOCK,source.RECEIPT,utility,stored.LOCK,stored.ROOT/"per_document.csv",
           stored.ROOT/"components/plan.json",source.OUT/"config.json",tokenizer_file,RAW,
           Path("scripts/query_layered_frontier.py"),Path("scripts/eval_olmo_vocab_tail_attention_metric.py"),
           Path("src/drydistill/query_compact.py"),Path("src/drydistill/eval_score.py"),
           Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/olmo_vocab_paired_parent.py")]
    REPORT.mkdir(parents=True,exist_ok=True)
    return source.seal(LOCK,{
        "pins":pins|{str(path):source.digest(path) for path in files},
        "student_files":receipt["sha256"],"teacher_files":native["teacher_files"],
        "raw_embedding_sha256":plan["dense_anchor_sha256"],"raw_embedding_source":str(source.ANCHOR),
        "rank":[OLD_RANK,NEW_RANK],"released":released,"planes":PLANES,"eligible_counts":sizes,
        "physical":{"teacher":7298011136,"rank384":physical,"rank256":physical-released,"rank256_rope198":physical},
        "settings":{"seed":SEED,"bootstrap":10000,"batch":source.BATCH,"chunk":source.CHUNK,
                    "fresh_window":source.WINDOW,"lag_context":PHASE_LENGTH},
        "difficult_c4":native["dataset"],"difficult_table":str(stored.ROOT/"per_document.csv"),"fresh_c4":new,
        "embedding_metric":plan["metric"],"selected_ids":plan["selected_ids"],
        "selection":"Rank all fully omitted (layer,head,frequency) with descending expected isolated plane "
                    "attention score squared using independent white query/key inputs, 2x2 Q/K Grams with "
                    "actual dense BF16 row gains, native local/full BF16-source frequencies represented in FP64 "
                    "for scoring, expected full-row RMS, and triangular native causal phase weights. "
                    "Ties use ascending layer/head/frequency. No scored examples enter the method.",
        "fitting":"Retain leading 256 inherited bases (stored last), and re-solve the same archived first-block "
                  "weight metric for exact original embedding minus both unchanged BF16 parent predictions. "
                  "For each changed projection recompute the same seeded eight-direction PCA plus diagonal "
                  "variance tail on the remaining omitted dense rows.",
        "comparison":"Primary fixed-count comparison against the original rank384 student on disjoint new C4. "
                     "Report old difficult C4 separately, rank256 at both cohorts as factorial dose control, "
                     "and paired teacher PPL against a +2% upper reference on each cohort.",
    })


def must_verify(path,pins):
    for name,h in pins.items():
        source.verify(path/name,h)


def weight_key(i,side,kind):
    return f"model.layers.{i}.self_attn.{side}_{kind}.weight"


def weight_pairs(teacher,i,device):
    return [(teacher.tensor(weight_key(i,s,"proj"),device),teacher.tensor(weight_key(i,s,"norm"),device))
            for s in ("q","k")]


def weighted_plane_gram(weight,gain):
    flat=weight.float()
    eps=1e-6
    # Replace the input-dependent RMS denominator by its isotropic-input mean.
    scale=(flat.square().sum()/WIDTH+eps).rsqrt()
    vectors=(flat*gain.float()[:,None]*scale).reshape(32,2,64,WIDTH).transpose(1,2)
    return (vectors @ vectors.mT).double()


def rank_planes(teacher,config,device):
    cfg=AutoConfig.from_pretrained(source.TEACHER,local_files_only=True)
    if cfg.rms_norm_eps!=1e-6 or cfg.hidden_size!=WIDTH or cfg.num_attention_heads!=32:
        raise ValueError("Changed native Q/K geometry")
    phase=policy(cfg,PHASE_LENGTH,device)
    lag=-torch.arange(PHASE_LENGTH,device=device,dtype=torch.float64)
    weights=(PHASE_LENGTH+lag)
    weights=weights/weights.sum()
    rot90=torch.tensor([[0.,-1.],[1.,0.]],device=device,dtype=torch.float64)
    pool=[]
    for i,mask in eligible(config).items():
        q,k=(weighted_plane_gram(*t) for t in weight_pairs(teacher,i,device))
        omega,scale=phase[i]
        angles=lag[:,None]*(omega.double()/PHASE_LENGTH)[None,:]
        cosine,sine=angles.cos(),angles.sin()
        mean=lambda term:(weights@term)[None,:,None,None]
        spun=rot90@k
        averaged=mean(cosine.square())*k+mean(cosine*sine)*(spun+spun.mT)+mean(sine.square())*(spun@rot90.T)
        proxy=(q*averaged).sum((-1,-2))*(scale**4/128)
        values=proxy.cpu()
        for h,f in mask.nonzero().tolist():
            pool.append((float(values[h,f]),i,h,f))
    if any(not np.isfinite(r[0]) or r[0]<0 for r in pool):
        raise ValueError("Invalid energy score")
    pool.sort(key=lambda row:(-row[0],*row[1:]))
    return pool


def fit_rank256(state, config, parts, plan, device):
    basis=state[BASIS][-NEW_RANK:].to(device).contiguous()
    metrics=source.first_block_metrics(state,config,device)
    m=plan["embedding_metric"]
    gram=(m["identity"]*torch.eye(WIDTH,device=device)+m["retained_weighted_query"]*metrics["q"]+
          m["retained_weighted_key"]*metrics["k"]+m["independent_head_value_output"]*metrics["ov"])
    chol=torch.linalg.cholesky((gram+gram.T)*0.5)
    with safe_open(Path(plan["raw_embedding_source"])/source.WORD,framework="pt") as snap:
        target=snap.get_tensor(EMBED)[plan["selected_ids"]].to(device,torch.float32)
    exact=state[EMBED].to(device)
    first,second=(exact[p["parents"].long()].float()*p["gain"][:,None].float() for p in parts)
    residual=((target-first)-second)@chol
    orthogonal,triangular=torch.linalg.qr((basis.float()@chol).T,mode="reduced")
    coefficient=torch.linalg.solve_triangular(triangular,(residual@orthogonal).T,upper=True).T.contiguous().bfloat16()
    old=torch.nn.functional.linear(state[COEFFICIENTS].to(device),state[BASIS].T.to(device)).float()
    new=torch.nn.functional.linear(coefficient,basis.T).float()
    errors={}
    for label,r in (("rank384",old),("rank256",new)):
        err=(r+first+second).bfloat16().float()-target
        errors[label]={"euclidean":float(err.square().sum()/target.square().sum()),
                       "weighted":float((err@chol).square().sum()/(target@chol).square().sum())}
    return basis.cpu(),coefficient.cpu(),errors


def seal_weights(role,state,config,mapping,old,changed,expected,plan):
    dest=WORK/role
    dest.mkdir(parents=True,exist_ok=True)
    for path in source.OUT.iterdir():
        if path.name not in (source.WORD,"config.json","mapping.json"):
            copyfile(path,dest/path.name)
    for name in (source.EXTRA,source.SECOND_PARENT,"tokenizer.json"):
        source.verify(dest/name,source.digest(source.OUT/name))
    base_count=sum(t.numel() for t in state.values())
    assert base_count+2*len(plan["selected_ids"])==expected
    save(dest/"config.json",config)
    save(dest/"mapping.json",{**mapping,"parameters":base_count,"effective_parameters":expected,
                              "plan_sha256":source.digest(LOCK)})
    partial=dest/"partial.safetensors"
    save_file(state,partial,metadata={"format":"pt"})
    partial.replace(dest/source.WORD)
    with safe_open(dest/source.WORD,framework="pt") as saved:
        if set(saved.keys())!=set(old) or not all(
            saved.get_tensor(k).view(torch.int16).equal((state[k] if k in changed else old[k]).view(torch.int16))
            for k in old
        ):
            raise ValueError("Physical BF16 roundtrip failed")
    return {"path":str(dest),"parameters":expected,"untouched_tensors":len(old)-len(changed),
            "sha256":{name:source.digest(dest/name) for name in (
                source.WORD,source.EXTRA,source.SECOND_PARENT,"tokenizer.json","config.json","mapping.json")}}


@torch.inference_mode()
def build(device):
    plan=freeze()
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    must_verify(source.OUT,plan["student_files"])
    must_verify(source.TEACHER,plan["teacher_files"])
    source.verify(Path(plan["raw_embedding_source"])/source.WORD,plan["raw_embedding_sha256"])
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    teacher=Weights(source.TEACHER)
    config=source.read(source.OUT/"config.json")
    pool=rank_planes(teacher,config,device)
    take=pool[:PLANES]
    planes=defaultdict(list)
    for score,i,h,f in take:
        planes[i].append((h,f))
    frozen={
        "protocol_sha256":source.digest(LOCK),"eligible":len(pool),
        "ranking":[{"score":s,"layer":i,"head":h,"frequency":f} for s,i,h,f in take],
        "proxy_energy_fraction":sum(r[0] for r in take)/sum(r[0] for r in pool),
        "seeded_rms_refit":"2026121997 + 2*zero_based_layer + (0 for q or 1 for k)",
    }
    source.seal(REPORT/"selection.json",frozen)
    print("frozen exact planes",PLANES,"in",len(planes),"layers",frozen["proxy_energy_fraction"],flush=True)
    old=load_file(source.OUT/source.WORD)
    factors=[load_file(source.OUT/name,device=str(device)) for name in (source.EXTRA,source.SECOND_PARENT)]
    basis,coefficient,errors=fit_rank256(old,config,factors,plan,device)
    state=old|{BASIS:basis,COEFFICIENTS:coefficient}
    mapping=source.read(source.OUT/"mapping.json")
    fixed={BASIS,COEFFICIENTS}
    result={}
    result["rank256"]=seal_weights("rank256",state,config,mapping,old,fixed,plan["physical"]["rank256"],plan)
    print("rank256 physical written",result["rank256"]["parameters"],errors,flush=True)
    restoration=[]
    eligible_masks=eligible(config)
    for i,values in sorted(planes.items()):
        chosen=[128*h+f+delta for h,f in values for delta in (0,64)]
        if not all(bool(eligible_masks[i][h,f]) for h,f in values):
            raise ValueError("Tried to restore a partially live plane")
        for j,(side,(dense,gain)) in enumerate(zip(("q","k"),weight_pairs(teacher,i,device),strict=True)):
            spec=config[PROJECTION_CONFIGS[side]][i]
            remove=torch.ones(WIDTH,dtype=torch.bool,device=device)
            remove[spec["keep"]]=False
            expected=state[weight_key(i,side,"proj")]
            if not torch.equal(dense[~remove].cpu(),expected[:-9]):
                raise ValueError("Retained Q/K differs from the original dense BF16 rows")
            unchanged_gain=state[weight_key(i,side,"norm")]
            if not torch.equal(gain.masked_fill(remove,0).cpu(),unchanged_gain):
                raise ValueError("Old Q/K gain mask differs from actual preserved dense gains")
            remove[chosen]=False
            w,g,keep=query_weights(dense,gain,remove,9,SEED+2*i+j,diagonal=True)
            if len(keep)!=len(spec["keep"])+len(chosen) or not torch.equal(w[:-9],dense[keep]):
                raise ValueError("New rank-tail representation did not recover exact main rows")
            wk,gk=(weight_key(i,side,k) for k in ("proj","norm"))
            state[wk],state[gk]=w.cpu().contiguous(),g.cpu().contiguous()
            spec["keep"]=keep.tolist()
            fixed.update((wk,gk))
            restoration.append({"layer":i,"side":side,"restored_rows":len(chosen),"physical_rank_rows":9,
                                "new_diagonal_energy":float(w[-1].float().square().sum()),
                                "new_tail_energy":float(w[-9:].float().square().sum())})
    result["rank256_rope198"]=seal_weights("rank256_rope198",state,config,mapping,old,fixed,
                                          plan["physical"]["rank256_rope198"],plan)
    if sum(x["restored_rows"]*WIDTH for x in restoration)!=plan["released"]:
        raise ValueError("Parameter finance differs from the restored rows")
    save(RECEIPT,{"protocol_sha256":source.digest(LOCK),"selection_sha256":source.digest(REPORT/"selection.json"),
                  "model":result,"embedding_error_fraction":errors,"recomputed_projections":restoration,
                  "new_calibration_tokens":0,"fit_forward_calls":0,"fit_backward_calls":0})
    print("sealed both physical entities",source.digest(RECEIPT),flush=True)


@torch.inference_mode()
def evaluate(role, device):
    plan=freeze()
    torch.cuda.set_device(device)
    if role=="teacher":
        must_verify(source.TEACHER,plan["teacher_files"])
        model=load_checkpoint(source.TEACHER,device)
    elif role=="rank384":
        must_verify(source.OUT,plan["student_files"])
        model=load_paired_parent_vocab(source.OUT,device)
    else:
        receipt=source.read(RECEIPT)
        source.verify(LOCK,receipt["protocol_sha256"])
        info=receipt["model"][role]
        target=Path(info["path"])
        must_verify(target,info["sha256"])
        model=load_paired_parent_vocab(target,device)
    if model.dtype!=torch.bfloat16 or sum(v.numel() for v in model.parameters())!=plan["physical"][role]:
        raise ValueError("Native reload did not respect the exact physical count and dtype")
    tok=Tokenizer.from_file(str(source.OUT/"tokenizer.json"))
    fresh=[s for r in plan["fresh_c4"]["records"] for s in wiki_windows(r["id"],r["ids"],source.WINDOW)]
    collections={"new_c4":fresh}
    if role in BRANCHES:
        spec=plan["difficult_c4"]
        collections["difficult_c4"]=list(sequences(Path(spec["dir"]),spec["task"],tok,spec["context"]))
    results={}
    with olmo_layer_rope(model):
        for label,docs in collections.items():
            results[label]=score_task(model,list(batches(docs,plan["settings"]["batch"])),
                                      plan["settings"]["chunk"],True)
            print(role,label,len(results[label]),sum(r["tokens"] for r in results[label]),flush=True)
            save(WORK/f"score_{role}.json",{"protocol_sha256":source.digest(LOCK),"records":results})
    del model
    gc.collect()
    torch.cuda.empty_cache()


def report():
    plan=freeze()
    raw={}
    for role in ROLES:
        path=WORK/f"score_{role}.json"
        data=source.read(path)
        source.verify(LOCK,data["protocol_sha256"])
        raw[role]=data["records"]
    rows=list(csv.DictReader(Path(plan["difficult_table"]).open()))
    for role,column in (("teacher","teacher"),("rank384","paired_rank384")):
        raw[role]["difficult_c4"]=[{"id":r["id"],"tokens":int(r["tokens"]),"nll":float(r[column])} for r in rows]
    pairs=(("rank384","teacher"),("rank256","teacher"),("rank256_rope198","teacher"),("rank256","rank384"),
           ("rank256_rope198","rank384"),("rank256_rope198","rank256"))
    table=[]
    for cohort in ("new_c4","difficult_c4"):
        for a,b in pairs:
            result,_=source.result_row(cohort,a,b,raw[a][cohort],raw[b][cohort],np.random.default_rng(SEED),plan)
            table.append(result)
    source.table(REPORT/"summary.csv",table)
    source.table(REPORT/"per_document.csv",[
        {"role":role,"cohort":cohort,**r} for role,all_rows in raw.items() for cohort,rows in all_rows.items() for r in rows
    ])
    save(REPORT/"quality.json",{
        "protocol_sha256":source.digest(LOCK),"checkpoint_sha256":source.digest(RECEIPT),
        "raw_sha256":{r:source.digest(WORK/f"score_{r}.json") for r in ROLES},
        "conclusions":table,"same_budget_new_c4_better":next(x["upper"]<0 for x in table if
          x["cohort"]=="new_c4" and x["role"]=="rank256_rope198" and x["reference"]=="rank384"),
    })
    for x in table:
        print(x,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","build","score","all","report"))
    parser.add_argument("--role",choices=ROLES)
    parser.add_argument("--device",default="cuda:2")
    opts=parser.parse_args()
    device=torch.device(opts.device)
    if opts.action=="freeze":
        freeze()
        print("locked",source.digest(LOCK),flush=True)
    elif opts.action=="build":
        build(device)
    elif opts.action=="score":
        if not opts.role:
            parser.error("--role is required")
        evaluate(opts.role,device)
    elif opts.action=="all":
        build(device)
        for arm in ("rank256_rope198","rank384","teacher","rank256"):
            evaluate(arm,device)
        report()
    else:
        report()
