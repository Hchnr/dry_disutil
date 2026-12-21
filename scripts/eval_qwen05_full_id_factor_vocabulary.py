"""Physically factor Qwen's tied vocabulary without deleting any original token ID."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from math import log
from pathlib import Path
import shutil
from time import monotonic
import unicodedata

from accelerate import init_empty_weights
import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from drydistill.qwen_vocab_subspace import SubspaceInput, SubspaceOutput
from scripts import eval_qwen05_arabic_capacity_exchange as parent
from scripts import eval_qwen05_han_bpe_row_exchange as han
from scripts import eval_qwen05_smollm2_tokenizer_mapping as base
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.verify_qwen05_smollm2_mapping_reload import load_visible_qwen

ROOT=parent.REPORT/"full_id_factor_vocabulary"
WORK=parent.WORK/"full_id_factor_vocabulary"
LOCK=ROOT/"protocol.json"
V,D,ANCHOR=151936,896,32768
SEED=20261219
CORPORA={"c4":Path("data/olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl"),
         "zh":Path("data/wiki40b_body_exchange_native_utf8/zh.jsonl"),
         "ar":Path("data/wiki40b_body_exchange_native_utf8/ar.jsonl")}
SPECS={"all_rank288":(0,288),"exact32768_rank122":(ANCHOR,122)}
ROLES=("teacher","cross49k","native49k",*SPECS.keys())
ASSETS=("config.json","generation_config.json","tokenizer.json","tokenizer_config.json","merges.txt","vocab.json")
read,seal=base.read,base.seal


def prior_rows(value):
    if isinstance(value,dict):
        if isinstance(value.get("id"),str)and isinstance(value.get("text"),str):
            yield value
        else:
            for x in value.values():
                yield from prior_rows(x)
    elif isinstance(value,list):
        for x in value:
            yield from prior_rows(x)


def freeze():
    if LOCK.exists():
        p=read(LOCK)
        for name,digest in p["sources"].items():
            verify(Path(name),digest)
        return p
    old=[q for q in sorted(base.ROOT.rglob("protocol.json"))if ROOT not in q.parents]
    earlier=[r for file in old for r in prior_rows(read(file))]
    ident=lambda x:han.audit.normalize(x.encode("utf-8")[:128].decode("utf-8",errors="ignore"))
    avoid={q["id"]for q in earlier}
    taken={ident(q["text"])for q in earlier}
    anchor=read(parent.REPORT/"artifacts.json")
    verify(parent.LOCK,anchor["protocol_sha256"])
    teacher=read(parent.LOCK)["existing"]["teacher"]
    cross,native=(anchor["models"][x]for x in ("cross_ar","native_ar"))
    mapfile=Path(cross["path"])/"row_exchange.json"
    verify(mapfile,cross["graphs_sha256"]["row_exchange.json"])
    oldmap=read(mapfile)["replacement_rows"]
    if len(oldmap)!=9216 or len({q["qwen_id"]for q in oldmap})!=9216:
        raise ValueError("Expected the original locked 8192 Han and 1024 Arabic exact row IDs")
    _,_,qv,sv,qa,sa=base.vocabularies()
    byte_rows={qv[x]for x in qv if len(base.payload(x))==1}
    if len(byte_rows)!=256:
        raise ValueError("Teacher must retain all baseline byte primitives")
    protected=byte_rows|{r["id"]for r in qa.values()}|{r["qwen_id"]for r in oldmap}
    exact=set(protected)
    for i in range(len(qv)):
        if len(exact)==ANCHOR:
            break
        exact.add(i)
    controls=qa.keys()|sa.keys()
    docs={}
    for d,path in CORPORA.items():
        rows=[json.loads(line)for line in path.read_text().splitlines()]
        chosen=[]
        for r in sorted(rows,key=lambda x:sha256(f"all-qwen-logical-rows-v1/{d}/{x['id']}".encode()).digest()):
            t=r["text"].encode()[:base.BYTE_CAP].decode("utf-8",errors="ignore")
            tag=ident(t)
            if r["id"]in avoid or tag in taken:
                continue
            if (len(t.encode())<128 or unicodedata.normalize("NFC",t)!=t or any(x in t for x in controls)
                    or (d=="zh"and sum(han.calibration.han(c)for c in t)<20)
                    or (d=="ar"and sum(parent.depth.arabic(c)for c in t)<20)):
                continue
            chosen.append({"id":r["id"],"text":t,"bytes":len(t.encode())})
            taken.add(tag)
            if len(chosen)==24:
                break
        if len(chosen)!=24:
            raise ValueError(f"Too few independently unused documents: {d}, {len(chosen)}")
        docs[d]=chosen
    files=(Path(__file__),Path(base.__file__),Path(han.__file__),Path(load_visible_qwen.__code__.co_filename),
           Path("src/drydistill/qwen_vocab_subspace.py"),parent.REPORT/"artifacts.json",mapfile,*old,
           *(base.SOURCE/name for name in ASSETS),*CORPORA.values(),
           Path("data/wiki40b_body_exchange_native_utf8/manifest.json"))
    body=teacher["parameters"]-V*D
    arms={tag:{"exact":n,"rank":r,"parameters":body+n*D+(V-n+D)*r}for tag,(n,r)in SPECS.items()}
    p={"sources":{str(f):sha(f)for f in files},"models":{"teacher":teacher,"cross49k":cross,"native49k":native},
       "logical_rows":V,"physical_budget_reference":cross["parameters"],"body_parameters":body,"factors":arms,
       "exact_ids":sorted(exact),"protected_exact_ids":sorted(protected),"docs":docs,"roles":ROLES,"calibration_tokens":0,
       "rules":"Preserve original full Qwen tokenizer, all original 151936 logical IDs and UTF-8 segment boundaries. "
               "Use uncentered FP64 fitted column covariance of source weights only. Top eigenvectors become BF16 "
               "basis; solve least squares for coefficients against that actual BF16 basis in FP64 once and round "
               "coefficients to BF16. Rank288 uses no dense rows. Rank122 protects the exact 9216 registered "
               "Han and Arabic IDs, original control IDs and byte primitives, then fills exact slots by original "
               "source ID. Both retain one parameter set reused at input and output without materializing a full matrix.",
       "test":"All model arms strictly loaded from their actual physical files. Three independent same-document "
              "domains exclude earlier Qwen tokenizer study contexts and calibration windows. BPB and paired 95% "
              "intervals compared to complete Qwen, 49k cross graph and 49k native graph with same byte cap. "
              "No method selection or weight fitting uses text. Report physical and temporary allocation separately."}
    ROOT.mkdir(parents=True,exist_ok=True)
    seal(LOCK,p)
    print("All original native IDs locked",sha(LOCK),arms,flush=True)
    return read(LOCK)


class RankVocabularyInput(nn.Module):
    def __init__(self,basis,coefficients):
        super().__init__()
        self.basis=basis
        self.coefficients=coefficients

    def forward(self,ids):
        return F.linear(F.embedding(ids,self.coefficients),self.basis.T)


class RankVocabularyOutput(RankVocabularyInput):
    @property
    def weight(self):
        return self.coefficients

    def forward(self,hidden):
        return F.linear(F.linear(hidden,self.basis),self.coefficients)


class AllInputWithWeight(RankVocabularyInput):
    @property
    def weight(self):
        return self.coefficients


def factor_matrix(E,seen,rank,device):
    start=monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    before=torch.cuda.memory_allocated(device)
    G=torch.zeros((D,D),device=device,dtype=torch.float64)
    for ids in seen.split(8192):
        X=E[ids].to(device=device,dtype=torch.float64)
        G.add_(X.T@X)
    eig,v=torch.linalg.eigh(G)
    B=v[:,-rank:].T.contiguous().bfloat16()
    B64=B.double()
    gram=B64@B64.T
    project=torch.linalg.solve(gram,B64).T.contiguous()
    cells=[]
    residual=[]
    energy=0.
    for ids in seen.split(8192):
        X=E[ids].to(device)
        options=(X.double()@project).bfloat16()
        actual=F.linear(options,B.T)
        cells.append(options.cpu())
        err=(X.float()-actual.float()).square().sum(-1).double()
        power=X.float().square().sum(-1).double()
        residual.append(torch.stack((err,power),dim=1).cpu())
        energy+=float(power.sum())
    W=torch.cat(cells)
    err,scale=torch.cat(residual).T
    info={"rank":rank,"tail_count":len(seen),"relative_residual_squared_sum_after_BF16":float(err.sum())/energy,
          "median_row_relative_squared_residual_after_BF16":float((err/scale.clamp_min(1e-15)).median()),
          "unrounded_captured_squared_energy":float(eig[-rank:].sum())/float(eig.sum()),
          "condition_of_actual_basis_gram":float(torch.linalg.cond(gram)),
          "seconds":round(monotonic()-start,3),"peak_temporary_cuda_allocated_bytes":torch.cuda.max_memory_allocated(device)-before}
    return B.cpu(),W,info


def export(p,device):
    WORK.mkdir(parents=True,exist_ok=True)
    teacher=Path(p["models"]["teacher"]["path"])
    verify(teacher/"model.safetensors",p["models"]["teacher"]["model_sha256"])
    raw=load_file(teacher/"model.safetensors")
    E=raw.pop(base.EMBED)
    if tuple(E.shape)!=(V,D)or E.dtype!=torch.bfloat16 or "lm_head.weight"in raw:
        raise ValueError("Origin physically persisted tied Qwen table mismatch")
    result={}
    for role,entry in p["factors"].items():
        r,n=entry["rank"],entry["exact"]
        exact=torch.tensor(p["exact_ids"]if n else [],dtype=torch.long)
        not_kept=torch.ones(V,dtype=torch.bool)
        not_kept[exact]=False
        tail=not_kept.nonzero().flatten()
        B,A,quality=factor_matrix(E,tail,r,device)
        path=WORK/role
        path.mkdir(parents=True,exist_ok=True)
        for name in ASSETS:
            shutil.copy2(teacher/name,path/name)
        trunk=path/"model.safetensors"
        vocab=path/"vocabulary.safetensors"
        values={"basis":B,"coefficients":A}
        if n:
            values["weight"]=E[exact]
        if not trunk.exists():
            save_file(raw,trunk,metadata={"format":"pt"})
        if not vocab.exists():
            save_file(values,vocab)
        wr,vo=load_file(trunk),load_file(vocab)
        if (wr.keys()!=raw.keys()or vo.keys()!=values.keys()
                or any(not torch.equal(wr[k].view(torch.int16),x.view(torch.int16))for k,x in raw.items())
                or any(not torch.equal(vo[k].view(torch.int16),x.view(torch.int16))for k,x in values.items())
                or sum(v.numel()for v in list(wr.values())+list(vo.values()))!=entry["parameters"]):
            raise ValueError("Physical body or exact/factored material did not roundtrip at declared budget")
        mapping=torch.empty(V,dtype=torch.long)
        mapping[exact]=torch.arange(n)
        mapping[tail]=torch.arange(n,V)
        receipt={"plan_sha256":sha(LOCK),"parameters":entry["parameters"],"rank":r,"exact_count":n,"logical_rows":V,
                 "model_sha256":sha(trunk),"vocabulary_sha256":sha(vocab),"tokenizer_sha256":sha(path/"tokenizer.json"),
                 "weights_bytes":trunk.stat().st_size+vocab.stat().st_size,"body_tensors_equal_to_teacher":len(raw),
                 "original_assets_sha256":{name:sha(teacher/name)for name in ASSETS},
                 "physical_factor_tensor_shapes":{k:list(w.shape)for k,w in values.items()},
                 "exact_logical_ids":exact.tolist(),"logical_to_physical":mapping.tolist()}
        seal(path/"factor_vocabulary.json",receipt)
        result[role]={k:v for k,v in receipt.items()if k not in ("exact_logical_ids","logical_to_physical")}|{
            "path":str(path),"storage_manifest_sha256":sha(path/"factor_vocabulary.json"),"fit_weight_error_and_memory":quality}
        print("physical native-ID factor",role,entry["parameters"],result[role]["model_sha256"][:12],quality["relative_residual_squared_sum_after_BF16"],flush=True)
        del wr,vo
    seal(ROOT/"artifacts.json",{"protocol_sha256":sha(LOCK),"models":result})
    return result


@torch.inference_mode()
def load_factorized_qwen(path,device):
    path=Path(path)
    m=read(path/"factor_vocabulary.json")
    for k,h in (("model.safetensors","model_sha256"),("vocabulary.safetensors","vocabulary_sha256")):
        verify(path/k,m[h])
    for k,h in m["original_assets_sha256"].items():
        verify(path/k,h)
    cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    if cfg.model_type!="qwen2"or cfg.vocab_size!=V or cfg.hidden_size!=D or not cfg.tie_word_embeddings:
        raise ValueError("Expected unchanged native Qwen config and the original logical vocabulary")
    with init_empty_weights(include_buffers=False):
        model=AutoModelForCausalLM.from_config(cfg,attn_implementation="sdpa")
    factors=load_file(path/"vocabulary.safetensors")
    count=m["exact_count"]
    if set(factors)!=(set(("basis","coefficients","weight"))if count else set(("basis","coefficients"))):
        raise ValueError("Unexpected persisted vocabulary factor tensor set")
    shared={k:nn.Parameter(v,requires_grad=False)for k,v in factors.items()}
    if count:
        ii=torch.tensor(m["logical_to_physical"],dtype=torch.long)
        if ii.shape!=(V,)or set(ii.tolist())!=set(range(V)):
            raise ValueError("Hybrid logical rows must form a complete bijection")
        iv=SubspaceInput(shared["weight"],shared["basis"],shared["coefficients"],ii)
        out=SubspaceOutput(shared["weight"],shared["basis"],shared["coefficients"],ii)
    else:
        iv=AllInputWithWeight(shared["basis"],shared["coefficients"])
        out=RankVocabularyOutput(shared["basis"],shared["coefficients"])
    model.set_input_embeddings(iv)
    model.set_output_embeddings(out)
    body=load_file(path/"model.safetensors")
    missing,new=model.load_state_dict(body,strict=False,assign=True)
    expected={f"{prefix}.{k}"for prefix in ("model.embed_tokens","lm_head")for k in shared}
    if set(missing)!=expected or new or any(w.is_meta for w in model.parameters()):
        raise ValueError(f"Native Qwen factor-body strict missing/unexpected audit failed: {missing}, {new}")
    model.generation_config=GenerationConfig.from_pretrained(path,local_files_only=True)
    model=model.to(device).eval()
    a,b=model.get_input_embeddings(), model.get_output_embeddings()
    if (sum(w.numel()for w in model.parameters())!=m["parameters"]or any(getattr(a,k)is not getattr(b,k)for k in shared)
            or any(w.dtype!=torch.bfloat16 for w in model.parameters())or model.config.vocab_size!=m["logical_rows"]):
        raise ValueError("Runtime Qwen BF16 factor sharing or physical budget differs")
    return model


def prepare(p):
    q,s,qv,sv,qa,sa=base.vocabularies()
    qb={i:base.payload(t)for t,i in qv.items()}
    qtok=Tokenizer.from_file(str(base.SOURCE/"tokenizer.json"))
    cross=han.HanExchangeBPE(Path(p["models"]["cross49k"]["path"]))
    native,qraw=load_visible_qwen(Path(p["models"]["native49k"]["path"]))
    vb={i:qb[j]for i,j in enumerate(native.student_to_graph_ids)if j in qb}
    rows,stat={},{}
    for d,docs in p["docs"].items():
        rows[d]=[]
        tally=Counter()
        for r in docs:
            a,edges=base.segment(r["text"],lambda x:qtok.encode(x,add_special_tokens=False).ids,qb)
            x,xe=base.segment(r["text"],cross.encode,cross.physical_bytes)
            n,ne=base.segment(r["text"],lambda x:native.encode(x,add_special_tokens=False).ids,vb)
            if native.graph_ids(r["text"])!=a or qraw.encode(r["text"],add_special_tokens=False).ids!=a:
                raise ValueError("The native reference graph differs from original frozen Qwen")
            char=set(np.cumsum([len(x.encode())for x in r["text"]]).tolist())
            tally.update(teacher_tokens=len(a),cross49k_tokens=len(x),native49k_tokens=len(n),
                         teacher_intra_utf8=sum(i not in char for i in edges[:-1]),
                         cross49k_intra_utf8=sum(i not in char for i in xe[:-1]),
                         native49k_intra_utf8=sum(i not in char for i in ne[:-1]))
            rows[d].append({"id":r["id"],"bytes":r["bytes"],"teacher":a,"cross49k":x,"native49k":n,
                            "all_rank288":a,"exact32768_rank122":a})
        stat[d]=dict(tally)
    seal(ROOT/"segmentation.json",{"protocol_sha256":sha(LOCK),"stats":stat,
         "both_factored_models_exact_original_teacher_token_id_sequences":True})
    return rows


def summarize(scores,p,artifacts,runtime):
    rng=np.random.default_rng(SEED)
    results={}
    for d,rows in p["docs"].items():
        ids=[q["id"]for q in rows]
        b=np.array([q["bytes"]for q in rows])
        boot=rng.integers(0,len(rows),(10000,len(rows)))
        x={}
        for r in ROLES:
            actual=scores[r][d]
            if [q["id"]for q in actual]!=ids or [q["bytes"]for q in actual]!=b.tolist():
                raise ValueError("New fixed-byte independent document pairing differs")
            x[r]=np.array([q["nll"]for q in actual])
        comparisons={}
        for a in SPECS:
            comparisons[a]={}
            for ref in ("teacher","cross49k","native49k",*SPECS):
                if ref==a:
                    continue
                change=x[a]-x[ref]
                comparisons[a][ref]={"delta_bpb":float(change.sum()/(log(2)*b.sum())),
                     "ci95_bpb":np.quantile(change[boot].sum(1)/(log(2)*b[boot].sum(1)),[.025,.975]).tolist()}
        results[d]={"n":len(rows),"bytes":int(b.sum()),"bpb":{k:float(v.sum()/(log(2)*b.sum()))for k,v in x.items()},
                    "comparisons":comparisons}
    seal(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"artifact_sha256":sha(ROOT/"artifacts.json"),
         "raw_sha256":sha(ROOT/"per_document.json"),"runtime_memory":runtime,"metrics":results,
         "native_assessment_forwards":sum(map(len,p["docs"].values()))*len(ROLES),
         "calibration_tokens":0,"construction_teacher_forwards":0,"construction_backward_calls":0})
    print("all native ID factor vocabulary result",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(gpu):
    p=freeze()
    device=f"cuda:{gpu}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        target=export(p,device)
        inputs=prepare(p)
        results,timing={},{}
        for r in ROLES:
            item=(target|p["models"])[r]
            folder=Path(item["path"])
            verify(folder/"model.safetensors",item["model_sha256"])
            torch.cuda.empty_cache()
            start=monotonic()
            model=load_factorized_qwen(folder,device)if r in SPECS else load_checkpoint(folder,device)
            torch.cuda.synchronize(device)
            loading=monotonic()-start
            idle=torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            started=monotonic()
            if r in SPECS:
                # The tied pure-factor input is not represented by a dense weight object. For scoring,
                # keep the native BF16 head and compute cross entropy in bounded chunks.
                results[r]=score_factor(model,inputs,r,device)
            else:
                results[r]=base.evaluate(model,inputs,item["boundary_id"],r,device)
            torch.cuda.synchronize(device)
            timing[r]={"observed_load_seconds":loading,"observed_document_loop_seconds":monotonic()-started,
                       "cuda_allocated_resident_bytes":idle,
                       "peak_extra_during_scoring_bytes":torch.cuda.max_memory_allocated(device)-idle,
                       "parameters":sum(x.numel()for x in model.parameters())}
            print("scored the same native texts",r,flush=True)
            del model
    seal(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"rows":results})
    summarize(results,p,target,timing)


def score_factor(net,items,role,device):
    result={}
    for domain,rows in items.items():
        values=[]
        for r in rows:
            ids=r[role]
            x=torch.tensor([[151643,*ids[:-1]]],device=device)
            y=torch.tensor(ids,device=device)
            hidden=net.model(x,use_cache=False).last_hidden_state[0]
            nll=0.
            for h,z in zip(hidden.split(128),y.split(128),strict=True):
                logits=net.lm_head(h)
                if logits.dtype!=torch.bfloat16 or logits.shape[-1]!=V:
                    raise ValueError("Expected complete original Qwen BF16 logits")
                nll+=float(F.cross_entropy(logits.float(),z,reduction="none").sum(dtype=torch.float64))
            if not np.isfinite(nll):
                raise ValueError("Nonfinite full factor scoring outcome")
            values.append({"id":r["id"],"bytes":r["bytes"],"tokens":len(ids),"nll":nll})
        result[domain]=values
    return result


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","run"))
    a.add_argument("--gpu",type=int,default=5)
    args=a.parse_args()
    torch.set_num_threads(6)
    freeze()if args.stage=="freeze"else run(args.gpu)
