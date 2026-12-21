"""Exchange complete OLMo rotary planes using the correlated dense logit error."""

import argparse
import csv
import gc
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoConfig

import eval_olmo_paired_parent_rope_exchange as old
import eval_olmo_vocab_paired_parent as source
from compression_nll import load_checkpoint
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights
from eval_olmo_vocab_tail_sides import host, old_c4_hosts_and_texts
from query_layered_frontier import policy

REPORT = source.ROOT / "crossplane_swap"
WORK = source.WORK / "crossplane_swap"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "construction.json"
RAW = Path("data/query_c4_host_holdout/cache/c4-validation.00002-of-00008.json.gz")
NAMESPACE = "olmo3-two-parent-correlated-rotary-swap-v1"
NAME = "rank384_crossplane"
LENGTHS, CAP, WIDTH = (512,2048),198,4096
DOCS, SEED = 96,2026121998


def fresh():
    hosts, hashes, pins = old_c4_hosts_and_texts()
    # Lock the earlier whole-group protocol so neither its hosts nor texts enter this new test.
    prior = [old.LOCK,*sorted(source.ROOT.parent.glob("**/plan.json"))]
    for path in prior:
        if REPORT in path.parents:
            continue
        before = (len(hosts),len(hashes))
        old.find_seen(source.read(path),hosts,hashes)
        if before != (len(hosts),len(hashes)):
            pins[str(path)] = source.digest(path)
    excluded = len(hosts)
    tok=Tokenizer.from_file(str(source.OUT/"tokenizer.json"))
    with gzip.open(RAW,"rt",encoding="utf8") as stream:
        rows=list(enumerate(map(json.loads,stream)))
    rows.sort(key=lambda item: hashlib.sha256(f"{NAMESPACE}/{item[0]}".encode()).digest())
    result=[]
    for i,row in rows:
        name=host(row)
        digest=hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not name or name in hosts or digest in hashes:
            continue
        ids=tok.encode(row["text"],add_special_tokens=False).ids[:source.WINDOW]
        if len(ids)<1024:
            continue
        result.append({"id":f"olmo-crossplane-c4-02-{i:06d}","host":name,"text_sha256":digest,"ids":ids})
        hosts.add(name)
        hashes.add(digest)
        if len(result)==DOCS:
            return {"records":result,"excluded_hosts":excluded,"source":str(RAW)},pins
    raise ValueError("The fixed validation shard has insufficient independent long documents")


def freeze():
    if LOCK.exists():
        plan=source.read(LOCK)
        for path,value in plan["pins"].items():
            source.verify(Path(path),value)
        return plan
    previous=source.read(old.LOCK)
    source.verify(old.LOCK,source.read(old.RECEIPT)["protocol_sha256"])
    source.verify(source.LOCK,source.read(source.RECEIPT)["plan_sha256"])
    if previous["physical"]["rank384"]!=6849500672:
        raise ValueError("Expected the same full paired-parent source")
    data,pins=fresh()
    raw=Path(previous["difficult_table"])
    previous_rows=old.REPORT/"per_document.csv"
    prev_refs=source.read(old.REPORT/"quality.json")
    if prev_refs["protocol_sha256"]!=source.digest(old.LOCK):
        raise ValueError("Previous independent controls differ from their locked settings")
    for r in ("rank384","teacher"):
        source.verify(old.WORK/f"score_{r}.json",prev_refs["raw_sha256"][r])
    fixed=[Path(__file__),Path(old.__file__),source.LOCK,source.RECEIPT,old.LOCK,old.RECEIPT,raw,previous_rows,
           RAW,source.OUT/"config.json",source.OUT/"tokenizer.json",source.TEACHER/"config.json",
           Path("scripts/query_layered_frontier.py"),Path("src/drydistill/query_compact.py"),
           Path("src/drydistill/eval_score.py"),Path("src/drydistill/olmo_rope.py")]
    REPORT.mkdir(parents=True,exist_ok=True)
    return source.seal(LOCK,{
        "pins":pins|{str(p):source.digest(p) for p in fixed},"student_files":previous["student_files"],
        "teacher_files":previous["teacher_files"],"physical":{"teacher":7298011136,"rank384":6849500672,NAME:6849500672},
        "selected_ids":previous["selected_ids"],"settings":{**previous["settings"],"seed":SEED},
        "fresh_c4":data,"previous_c4":previous["fresh_c4"],"difficult_c4":previous["difficult_c4"],
        "difficult_table":str(raw),"prior_table":str(previous_rows),"prior_raw":{k:prev_refs["raw_sha256"][k]
          for k in ("rank384","teacher")},"phase_contexts":list(LENGTHS),"max_swaps":CAP,
        "design":"Compute the entire masked-versus-dense bilinear error for independent isotropic inputs at "
                 "native causal relative positions. Include all partially retained Q/K coordinates. Compare "
                 "fully retained and fully missing planes in the same layer/head. Accept only improvement in "
                 "both 512 and 2048 causal phase ensembles, at least one part per 100,000 of that head's "
                 "original squared error in each ensemble. Select at most one swap per head, then up to 198 "
                 "swaps by largest absolute minimum gain across the two contexts. Deterministic coordinate tie "
                 "break. No corpus or model outputs are read by the selector. Refit the original eight linear "
                 "plus one diagonal RMS rows on each changed mask.",
        "criterion":"Primary compares new C4 to the original same-parameter model, paired interval lower than "
                    "zero. Preserve independently frozen old C4 cohorts and report upper relative to teacher "
                    "against +2% separately.",
    })


def term_geometry(device):
    f=torch.arange(64,device=device)
    q=torch.stack((f,f+64,f,f+64),1).flatten()
    k=torch.stack((f,f+64,f+64,f),1).flatten()
    return q,k


def phase_gram(frequencies,length):
    d=torch.arange(length,device=frequencies.device,dtype=torch.float64)
    angle=-d[:,None]*frequencies.double()[None,:]
    c,s=angle.cos(),angle.sin()
    features=torch.stack((c,c,-s,s),2).flatten(1)
    weighted=(length-d)/(length*(length+1)/2)
    return features.T @ (weighted[:,None]*features)


def row_gram(weight,gain,index):
    weight=weight.float()
    rms=(weight.square().sum()/WIDTH+1e-6).rsqrt()
    rows=(weight*gain.float()[:,None]*rms).reshape(32,128,WIDTH)
    gram=(rows @ rows.mT).double()
    return gram.index_select(1,index).index_select(2,index)


def all_masks(config):
    output=[]
    for i in range(32):
        keep=torch.zeros((2,32*128),dtype=torch.bool)
        for j,side in enumerate(("q","k")):
            spec=config[PROJECTION_CONFIGS[side]][i]
            if spec["rank"]!=9 or not spec["diagonal"]:
                raise ValueError("Expected the original eight linear and one diagonal row geometry")
            keep[j,spec["keep"]]=True
        output.append(keep.view(2,32,128))
    return output


def objective(kernel,missing):
    # The quadratic form is the exact Frobenius sum for the stated input model.
    vector=missing.to(kernel.dtype)
    grad=(kernel @ vector.unsqueeze(-1)).squeeze(-1)
    value=(grad*vector).sum(-1)
    g=grad.reshape(32,64,4).sum(2)
    h=kernel.reshape(32,64,4,64,4).sum((2,4))
    diag=h.diagonal(dim1=1,dim2=2)
    # Row r is removed, column a is restored.
    change=2*(g[:,:,None]-g[:,None,:])+diag[:,:,None]+diag[:,None,:]-2*h
    return value,change,diag


def predicted_score(block,mask):
    return (mask.to(block.dtype) @ block @ mask.to(block.dtype)).item()


def evaluate_geometry(teacher,config,device):
    cfg=AutoConfig.from_pretrained(source.TEACHER,local_files_only=True)
    if cfg.rms_norm_eps!=1e-6 or cfg.hidden_size!=WIDTH or cfg.num_attention_heads!=32:
        raise ValueError("Unexpected native geometry")
    frequencies=policy(cfg,LENGTHS[-1],device)
    qidx,kidx=term_geometry(device)
    tables, head_swaps, baseline = {},[],np.zeros(len(LENGTHS))
    eligible_swaps=0
    for layer,mask in enumerate(all_masks(config)):
        live=mask.to(device)
        missing=~(live[0].index_select(1,qidx)&live[1].index_select(1,kidx))
        entirely_kept=live.view(2,32,2,64).all(0).all(1)
        entirely_absent=~live.view(2,32,2,64).any(0).any(1)
        allowed=entirely_kept[:,:,None]&entirely_absent[:,None,:]
        omega,multiplier=frequencies[layer]
        kind=cfg.layer_types[layer]
        if kind not in tables:
            tables[kind]=[phase_gram(omega/LENGTHS[-1],d)*(multiplier**4/128) for d in LENGTHS]
        (qw,qg),(kw,kg)=old.weight_pairs(teacher,layer,device)
        products=row_gram(qw,qg,qidx)*row_gram(kw,kg,kidx)
        kernels=[products*f for f in tables[kind]]
        stats=[objective(kernel,missing) for kernel in kernels]
        value,change,diag=(torch.stack(x) for x in zip(*stats,strict=True))
        baseline+=value.sum(1).cpu().numpy()
        good=allowed & (-change>value[:,:,None,None]*1e-5).all(0)
        eligible_swaps+=int(good.sum())
        candidates=(-change).amin(0).masked_fill(~good,-torch.inf)
        score,index=candidates.flatten(1).max(1)
        for head in good.flatten(1).any(1).nonzero().flatten().tolist():
            r,a=divmod(int(index[head]),64)
            revised=missing[head].clone()
            revised[r*4:r*4+4]=True
            revised[a*4:a*4+4]=False
            new=[predicted_score(k[head],revised) for k in kernels]
            delta=change[:,head,r,a].tolist()
            original=value[:,head].tolist()
            if not np.allclose(np.subtract(new,original),delta,atol=1e-10,rtol=1e-9):
                raise ValueError("Fast pair ranking failed verification by the full quadratic objective")
            head_swaps.append({
                "layer":layer,"head":head,"drop":r,"restore":a,"minimum_gain":float(score[head]),
                "score_before":original,"score_after":new,
                "diagonal_only_error_change":(diag[:,head,r]-diag[:,head,a]).tolist(),
            })
    head_swaps.sort(key=lambda x:(-x["minimum_gain"],x["layer"],x["head"],x["drop"],x["restore"]))
    chosen=head_swaps[:CAP]
    if not chosen:
        raise ValueError("No robust complete-plane Q/K swap under the frozen two-context criterion")
    delta=np.asarray([np.subtract(x["score_after"],x["score_before"]) for x in chosen]).sum(0)
    return chosen,{
        "independent_heads_with_candidate":len(head_swaps),"eligible_swaps":eligible_swaps,
        "squared_error_before":baseline.tolist(),"squared_error_after":(baseline+delta).tolist(),
        "relative_error_reduction":(-delta/baseline).tolist(),
        "swaps_with_isolated_cost_nonnegative_at_2048":sum(x["diagonal_only_error_change"][-1]>=0 for x in chosen),
    }


@torch.inference_mode()
def build(device):
    plan=freeze()
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    old.must_verify(source.OUT,plan["student_files"])
    old.must_verify(source.TEACHER,plan["teacher_files"])
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    teacher=Weights(source.TEACHER)
    config=source.read(source.OUT/"config.json")
    chosen,bounds=evaluate_geometry(teacher,config,device)
    select={"protocol_sha256":source.digest(LOCK),"selected":chosen,**bounds}
    source.seal(REPORT/"selection.json",select)
    print("selected swaps",len(chosen),bounds,flush=True)
    per_layer=defaultdict(list)
    for row in chosen:
        per_layer[row["layer"]].append(row)
    state=source.load_file(source.OUT/source.WORD)
    data=state.copy()
    changed=set()
    for i,swaps in sorted(per_layer.items()):
        for j,(side,(dense,gain)) in enumerate(zip(("q","k"),old.weight_pairs(teacher,i,device),strict=True)):
            spec=config[PROJECTION_CONFIGS[side]][i]
            remove=torch.ones(WIDTH,dtype=torch.bool,device=device)
            remove[spec["keep"]]=False
            baseline=remove.clone()
            key,norm=[old.weight_key(i,side,k) for k in ("proj","norm")]
            if not dense[~remove].cpu().view(torch.int16).equal(state[key][:-9].view(torch.int16)):
                raise ValueError("Source live matrix differs from stored dense rows")
            for row in swaps:
                h,r,a=(row[k] for k in ("head","drop","restore"))
                fallen=[128*h+r,128*h+r+64]
                restored=[128*h+a,128*h+a+64]
                if bool(remove[fallen].any()) or not bool(remove[restored].all()):
                    raise ValueError("The requested exchange needs an exact fully live/fully absent pair")
                remove[fallen],remove[restored]=True,False
            if not baseline.view(32,128).sum(1).equal(remove.view(32,128).sum(1)):
                raise ValueError("An exchange moved row budget across heads")
            w,g,keep=query_weights(dense,gain,remove,9,SEED+2*i+j,diagonal=True)
            if len(keep)!=len(spec["keep"]) or not w[:-9].view(torch.int16).equal(dense[keep].view(torch.int16)):
                raise ValueError("The native RMS refit changed the prescribed physical budget")
            data[key],data[norm]=w.cpu(),g.cpu()
            spec["keep"]=keep.tolist()
            changed.update((key,norm))
    if len(changed)!=4*len(per_layer) or not all(data[k] is state[k] for k in data if k not in changed):
        raise ValueError("Unexpected tensor changes outside swapped Q/K projections")
    with patch.multiple(old,WORK=WORK,LOCK=LOCK):
        result=old.seal_weights(NAME,data,config,source.read(source.OUT/"mapping.json"),state,changed,
                                plan["physical"][NAME],plan)
    save(RECEIPT,{
        "protocol_sha256":source.digest(LOCK),"selection_sha256":source.digest(REPORT/"selection.json"),
        "model":result,"changed_tensors":sorted(changed),"exchanged_planes":len(chosen),
        "recomputed_projections":2*len(per_layer),"per_head_row_counts_preserved":True,"new_calibration_tokens":0,
        "new_model_forwards":0,"new_backwards":0,
    })
    print("sealed native exchange",result["parameters"],source.digest(RECEIPT),flush=True)


@torch.inference_mode()
def evaluate(role,device):
    plan=freeze()
    torch.cuda.set_device(device)
    if role == NAME:
        receipt=source.read(RECEIPT)
        source.verify(LOCK,receipt["protocol_sha256"])
        path=Path(receipt["model"]["path"])
        old.must_verify(path,receipt["model"]["sha256"])
        model=load_paired_parent_vocab(path,device)
    elif role == "rank384":
        old.must_verify(source.OUT,plan["student_files"])
        model=load_paired_parent_vocab(source.OUT,device)
    else:
        old.must_verify(source.TEACHER,plan["teacher_files"])
        model=load_checkpoint(source.TEACHER,device)
    if model.dtype!=torch.bfloat16 or sum(p.numel() for p in model.parameters())!=plan["physical"][role]:
        raise ValueError("Wrong native BF16 checkpoint or parameter count")
    def windows(key):
        return [s for row in plan[key]["records"] for s in wiki_windows(row["id"],row["ids"],source.WINDOW)]
    groups={"fresh_c4":windows("fresh_c4")}
    if role==NAME:
        groups["previous_c4"]=windows("previous_c4")
        d=plan["difficult_c4"]
        tok=Tokenizer.from_file(str(source.OUT/"tokenizer.json"))
        groups["difficult_c4"]=list(sequences(Path(d["dir"]),d["task"],tok,d["context"]))
    output={}
    with olmo_layer_rope(model):
        for key,rows in groups.items():
            output[key]=score_task(model,list(batches(rows,plan["settings"]["batch"])),plan["settings"]["chunk"],True)
            print(role,key,len(output[key]),sum(r["tokens"] for r in output[key]),flush=True)
            save(WORK/f"score_{role}.json",{"protocol_sha256":source.digest(LOCK),"records":output})
    del model
    gc.collect()
    torch.cuda.empty_cache()


def report():
    plan=freeze()
    records={}
    for role in (NAME,"rank384","teacher"):
        current=source.read(WORK/f"score_{role}.json")
        source.verify(LOCK,current["protocol_sha256"])
        records[role]=current["records"]
    difficult=list(csv.DictReader(Path(plan["difficult_table"]).open()))
    with Path(plan["prior_table"]).open() as f:
        prior=list(csv.DictReader(f))
    for role,column in (("teacher","teacher"),("rank384","paired_rank384")):
        records[role]["difficult_c4"]=[{"id":row["id"],"tokens":int(row["tokens"]),"nll":float(row[column])}
                                       for row in difficult]
        idx=old.WORK/f"score_{role}.json"
        source.verify(idx,plan["prior_raw"][role])
        records[role]["previous_c4"]=[{"id":row["id"],"tokens":int(row["tokens"]),"nll":float(row["nll"])}
                                      for row in prior if row["role"]==role and row["cohort"]=="new_c4"]
        if records[role]["previous_c4"]!=source.read(idx)["records"]["new_c4"]:
            raise ValueError("Previous independent fresh control archive changed")
    summary=[]
    for cohort in ("fresh_c4","previous_c4","difficult_c4"):
        for a,b in ((NAME,"rank384"),(NAME,"teacher"),("rank384","teacher")):
            row,_=source.result_row(cohort,a,b,records[a][cohort],records[b][cohort],np.random.default_rng(SEED),plan)
            summary.append(row)
            print(row,flush=True)
    source.table(REPORT/"summary.csv",summary)
    source.table(REPORT/"per_document.csv",[
        {"role":role,"cohort":cohort,**r}
        for role,sets in records.items() for cohort,rows in sets.items() for r in rows
    ])
    save(REPORT/"quality.json",{
        "protocol_sha256":source.digest(LOCK),"checkpoint_sha256":source.digest(RECEIPT),
        "raw_sha256":{r:source.digest(WORK/f"score_{r}.json") for r in records},"summary":summary,
        "primary_superiority":summary[0]["upper"]<0,
    })


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","build","score","report","all"))
    cli.add_argument("--role",choices=(NAME,"rank384","teacher"))
    cli.add_argument("--device",default="cuda:2")
    args=cli.parse_args()
    device=torch.device(args.device)
    if args.action=="freeze":
        freeze()
        print("frozen",source.digest(LOCK),flush=True)
    elif args.action=="build":
        build(device)
    elif args.action=="score":
        if not args.role:
            cli.error("--role is required")
        evaluate(args.role,device)
    elif args.action=="report":
        report()
    else:
        build(device)
        for role in (NAME,"rank384","teacher"):
            evaluate(role,device)
        report()
