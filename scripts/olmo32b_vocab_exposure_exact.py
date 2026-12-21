"""Give genuinely observed OLMo 32B input-tail IDs exact rows under the prior byte cap."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_vocab_branch_metric as branch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch

base, shared, loader = branch.base, branch.shared, branch.loader
REPORT = branch.REPORT / "observed_exposure_reallocation"
LOCK = REPORT / "protocol.json"
OUT = branch.OUT / "observed_exposure_reallocation"
ROLE = "observed_exact_33"
TRAIN = shared.REPORT / "pg19_training_context_fit_120/protocol.json"
WIKI = Path("data/eval/wiki_train.jsonl")
WIKI_MANIFEST = WIKI.with_name("manifest.json")
INDEX = "model.safetensors.index.json"
MANIFEST = "vocab_branch.json"
SHARDS = ("embedding_common.safetensors", "embedding_indices.safetensors", "embedding_coefficients.safetensors")
E = branch.PREFIX
RESTORE, NEW_RANK = 33, 378
RULE = "32b-frequent-exact-input-rank-v1/"
INITIAL_CODE = OUT.parent / "observed_exposure_frozen_source.py"


def seal(path, value):
    if path.is_file():
        if base.read(path) != json.loads(json.dumps(value)):
            raise ValueError(f"Previously sealed evidence changed: {path}")
    else:
        shared.save(path, value)


def checked(f, expected):
    if shared.sha256(f) != expected:
        raise ValueError(f"Frozen independent source changed: {f}")


def exposure_data(tokenizer, mask):
    pool = base.read(TRAIN)["training"]
    books = pool["books"]
    if len(books) != 2 or len({b["id"] for b in books}) != 2:
        raise ValueError("Expected two originally author-pinned PG19 train books")
    forbidden = {str(book).rsplit("-",1)[-1] for folder in ("pg19","pg19_long")
                 for manifest in base.read(Path("data")/folder/"manifest.json").values() for book in manifest["books"]}
    if any(len(b["ids"]) != 2048 or "/train/" not in b["source"] or b["id"] in forbidden for b in books):
        raise ValueError("PG19 calibration borrowed a non-training book or altered the native 2048 input")
    meta = base.read(WIKI_MANIFEST)["wiki_train"]
    checked(WIKI, meta["sha256"])
    if not meta["source"].rsplit("/",1)[-1].startswith("train-"):
        raise ValueError("WikiText manifest does not identify author train")
    rows = [json.loads(l) for l in WIKI.read_text().splitlines()][32:]
    ordered = sorted(rows,key=lambda row:sha256(f"{RULE}{row['id']}".encode()).digest())
    wiki=[]
    for row in ordered:
        if len(row["text"])<8000 or not row["id"].startswith("train-"):
            continue
        ids=tokenizer.encode(row["text"],add_special_tokens=False).ids[:2048]
        if len(ids)==2048:
            wiki.append({"id":row["id"],"ids":ids,"text_sha256":sha256(row["text"].encode()).hexdigest()})
        if len(wiki)==6:
            break
    if len(wiki)!=6:
        raise ValueError("Need six additional exact-size, disjoint WikiText training articles")
    pc=Counter(i for row in books for i in row["ids"] if i in mask)
    wc=Counter(i for row in wiki for i in row["ids"] if i in mask)
    chosen=sorted(pc.keys()|wc.keys(),key=lambda i:(-3*pc[i]-wc[i],i))
    if len(chosen)<RESTORE:
        raise ValueError("Frozen pool cannot support 33 genuine observed old tail IDs")
    restored=chosen[:RESTORE]
    return {"pg19":books,"wikitext2":wiki,"pg19_tokens":4096,"wikitext2_tokens":12288,
            "exposure_by_id":[{"id":i,"pg_count":pc[i],"wiki_count":wc[i],"balanced_count":3*pc[i]+wc[i]} for i in chosen],
            "restored_teacher_ids":restored,"original_tail_occurrences":sum(pc.values())+sum(wc.values()),
            "restored_occurrences":sum(pc[i]+wc[i] for i in restored)}


def freeze():
    if LOCK.exists():
        p=base.read(LOCK)
        for f,d in p["source_sha256"].items():
            path = Path(f)
            if path.resolve() == Path(__file__).resolve() and shared.sha256(path) != d:
                checked(INITIAL_CODE,d)
                seal(REPORT/"serialization_compatibility.json",{
                    "protocol_sha256":shared.sha256(LOCK),"archived_source_sha256":d,
                    "execution_source_sha256":shared.sha256(path),
                    "change":"The generic standalone weight verifier requires BF16. Compare our own layout and parent index tensors "
                             "as serialized int32 with exact values, and retain before/after bitwise checked BF16 weight verification.",
                    "before_failure_assessment_forwards":0})
                continue
            checked(path,d)
        return p
    oldfile=branch.REPORT/"protocol.json"
    old=base.read(oldfile)
    builtfile=branch.REPORT/"construction.json"
    built=base.read(builtfile)
    checked(oldfile,built["protocol_sha256"])
    original=base.read(shared.REPORT/"protocol.json")
    parent=branch.PARENT
    proof=built["roles"]["shared_metric"]
    src=Path(proof["folder"])
    prior=base.read(src/MANIFEST)
    if prior["tail_ids"]!=old["mask"] or prior["physical_parameters"]!=old["parameters"]:
        raise ValueError("The portable original and shared calibration refer to different physical models")
    tokenizer=Tokenizer.from_file(str(parent/"tokenizer.json"))
    exposures=exposure_data(tokenizer,set(old["mask"]))
    tail=sorted(set(old["mask"])-set(exposures["restored_teacher_ids"]))
    n0,N,W,r=old["parameters"],old["vocab_size"],old["hidden_size"],old["rank"]
    before=len(old["mask"]); after=len(tail)
    param_diff=(before-after)*W+(after+W)*NEW_RANK-(before+W)*r+after-before
    new_n=n0+param_diff
    if before-after!=RESTORE or old["rank"]!=384 or new_n>n0 or set(tail)&set(exposures["restored_teacher_ids"]):
        raise ValueError("The fixed shape does not satisfy original 4.3512%-budget nested mask")
    from score_sharded_olmo_qk import TASKS
    files=(Path(__file__),Path(branch.__file__),Path(shared.__file__),Path(loader.__file__),parent/"standalone.json",
           parent/"tokenizer.json",parent/INDEX,parent/"overlay.json",TRAIN,WIKI,WIKI_MANIFEST,oldfile,builtfile,
           shared.REPORT/"protocol.json",src/MANIFEST,src/INDEX,src/"overlay.json",*(src/f for f in SHARDS),
           Path("data/pg19/manifest.json"),Path("data/pg19_long/manifest.json"),
           *(folder/f"{task}.jsonl" for task,folder in TASKS.items()),
           *(branch.REPORT/"shared_metric"/"development"/f"{task}.jsonl" for task in TASKS),
           branch.REPORT/"shared_metric"/"generation.json",branch.REPORT/"shared_metric"/"development.json",
           branch.REPORT/"shared_metric"/"fresh_c4.jsonl",branch.REPORT/"teacher"/"fresh_c4.jsonl")
    p={"source_sha256":{str(f):shared.sha256(f) for f in files},"rank":NEW_RANK,"old_rank":old["rank"],"old_mask":old["mask"],
       "mask":tail,"vocab_size":N,"hidden_size":W,"parameters":new_n,"physical_parameter_delta":param_diff,
       "estimated_payload_delta_bytes":param_diff*2-RESTORE*4,
       "restored_count":RESTORE,"exposure":exposures,"same_budget_shared":proof,
       "anchor_folder":str(parent),"split_at":32,"development":original,
       "old_score_folder":str(branch.REPORT/"shared_metric"),"old_fresh_records":old["fresh"],
       "selection":"33 genuine observed IDs ranked by 3*PG count + Wiki count, then old native ID. Both domains have "
                   "equal weight per fixed corpus once normalized, using only archive train. The intended 200–500 real observed "
                   "IDs were infeasible: this exact 16,384-position pool has 35 observed compressed IDs. Keep top 378 of the "
                   "existing ordered 384 metric eigenvectors, refit static normal-equation coefficients only. Preserve every "
                   "original parent ID and BF16 gain for surviving rows, keep output head and body bitwise.",
       "admission":"Use exact original 32B native parent/physical shared weights controls, paired dev PG19/C4 and same original "
                   "independently frozen 96 C4 corpus. Both dev and fresh paired teacher upper at most 1.02 required "
                   "before testing exact original 2K PG19/C4 and 8K PG19 holdouts."}
    REPORT.mkdir(parents=True,exist_ok=True)
    seal(LOCK,p)
    print("Authentic old tail exposure",shared.sha256(LOCK),len(exposures["exposure_by_id"]),
          exposures["restored_occurrences"],exposures["original_tail_occurrences"],"parameters",new_n,flush=True)
    return base.read(LOCK)


def export(p,data):
    src=Path(p["same_budget_shared"]["folder"])
    baseline=base.read(src/MANIFEST)
    OUT.mkdir(parents=True,exist_ok=True)
    for x in src.iterdir():
        if x.is_file() and x.name not in (*SHARDS,MANIFEST,INDEX):
            branch.link(x,OUT/x.name)
    for name,arrays in data.items():
        stage=OUT/(name+".incomplete")
        save_file(arrays,stage)
        stage.replace(OUT/name)
        if name == SHARDS[1]:
            with safe_open(OUT/name,framework="pt",device="cpu") as f:
                if set(f.keys()) != set(arrays) or any(f.get_tensor(k).dtype != torch.int32 or
                                                       not torch.equal(f.get_tensor(k),v) for k,v in arrays.items()):
                    raise ValueError("Native int32 layout and ancestor indices changed")
        else:
            base.verify_shard(OUT/name, arrays, arrays)
    model_index=base.read(src/INDEX)
    model_index["metadata"]["total_size"]=2*p["parameters"]
    seal(OUT/INDEX,model_index)
    changed={name:shared.sha256(OUT/name) for name in (*SHARDS,INDEX)}
    new_manifest={"format":baseline["format"],"role":ROLE,"vocab_size":p["vocab_size"],"tail_ids":p["mask"],
                  "physical_parameters":p["parameters"],"files":baseline["files"]|changed}
    seal(OUT/MANIFEST,new_manifest)
    oldbytes=sum(f.stat().st_size for f in src.iterdir() if f.is_file())
    newbytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())
    delta=sum((OUT/f).stat().st_size-(src/f).stat().st_size for f in SHARDS)
    if delta>0 or newbytes>oldbytes:
        raise ValueError("Artifact physical storage is larger than the near-matched old shared budget")
    for filename in new_manifest["files"]:
        if filename not in (*SHARDS,INDEX) and not (OUT/filename).samefile(src/filename):
            raise ValueError("An original non-embedding tensor is not its exact archived shard")
    return {"folder":str(OUT),"files":new_manifest["files"],"parameters":p["parameters"],
            "physical_manifest_sha256":shared.sha256(OUT/MANIFEST),"embedding_file_delta_bytes":delta,
            "entire_checkpoint_folder_delta_bytes":newbytes-oldbytes,"baseline_dir_bytes":oldbytes,"candidate_dir_bytes":newbytes}


@torch.inference_mode()
def build(p,device):
    proof=REPORT/"construction.json"
    if proof.is_file():
        val=base.read(proof); checked(LOCK,val["protocol_sha256"]); return val
    start=monotonic()
    src=Path(p["same_budget_shared"]["folder"])
    oldbase=load_file(src/SHARDS[0],device=str(device))
    oldindex=load_file(src/SHARDS[1],device=str(device))
    oldcoef=load_file(src/SHARDS[2],device=str(device))[E+"coefficients"]
    parent=Path(p["anchor_folder"])
    cfg=base.read(parent/"config.json")
    compacts=base.read(parent/"overlay.json")["projections"]
    with loader.TensorShards(parent,loader.source_index(parent)) as shards:
        true=shards.weight(E+"weight").to(device)
        M,_,_,_=branch.first_metric(shards,cfg,compacts,device)
    order=oldindex["layout"].long().argsort()
    old_n=p["vocab_size"]-len(p["old_mask"])
    oldexact=order[:old_n]
    oldtail=order[old_n:]
    if (oldtail.tolist()!=sorted(p["old_mask"])
        or not torch.equal(oldbase[E+"weight"].view(torch.int16),true[oldexact].view(torch.int16))):
        raise ValueError("Archived logical map or exact base input row diverges")
    restored=torch.tensor(p["exposure"]["restored_teacher_ids"],device=device)
    remaining=~torch.isin(oldtail,restored)
    new_tail=oldtail[remaining]
    new_exact=torch.cat((oldexact,restored)).sort().values
    if new_tail.tolist()!=p["mask"] or new_exact.numel()+new_tail.numel()!=p["vocab_size"]:
        raise ValueError("Nested exact reallocation changed the original ID namespace")
    structure=torch.empty(len(true),dtype=torch.int32,device=device)
    structure[new_exact]=torch.arange(len(new_exact),dtype=torch.int32,device=device)
    structure[new_tail]=torch.arange(len(new_exact),len(true),dtype=torch.int32,device=device)
    ancestor=oldexact[oldindex["parents"].long()]
    new_parents=structure[ancestor[remaining]]
    gain=oldbase[E+"gain"]
    basis0=oldbase[E+"basis"]
    basis=basis0[-p["rank"]:].contiguous()
    metric_times_basis=M@basis.float().T
    chol=torch.linalg.cholesky(basis.float()@metric_times_basis)
    target=true[oldtail].float()-true[ancestor].float()*gain[:,None].float()
    cols=[]
    for x in target[remaining].split(512):
        rhs=x@metric_times_basis
        cols.append(torch.cholesky_solve(rhs.T.contiguous(),chol).T.bfloat16().contiguous())
    coef=torch.cat(cols)
    changed_parameters=(len(new_exact)*p["hidden_size"]+basis.numel()+coef.numel()+len(new_tail)
                       -oldbase[E+"weight"].numel()-basis0.numel()-oldcoef.numel()-gain.numel())
    if changed_parameters!=p["physical_parameter_delta"] or not torch.isfinite(coef).all():
        raise ValueError("Real coefficient geometry is inconsistent with the old-budget proof")
    # Weighted proxy on direct original rows, including exact restoration of observed IDs.
    before=[]; after=[]
    cursor=0
    for offset in range(0,len(oldtail),512):
        end=min(offset+512,len(oldtail))
        t=target[offset:end]
        e=t-oldcoef[offset:end].float()@basis0.float()
        before.append(((e@M)*e).sum(-1))
        part=remaining[offset:end]
        e_new=t[part]-coef[cursor:cursor+int(part.sum())].float()@basis.float()
        cursor+=int(part.sum())
        cells=e.new_zeros(len(part))
        cells[part]=((e_new@M)*e_new).sum(-1)
        after.append(cells)
    before=torch.cat(before); after=torch.cat(after)
    pg=torch.zeros(len(true),device=device); wiki=pg.clone()
    for i in p["exposure"]["exposure_by_id"]:
        pg[i["id"]]=i["pg_count"]; wiki[i["id"]]=i["wiki_count"]
    risks={}
    for name,w in (("uniform",torch.ones_like(before)),("pg19_training",pg[oldtail]),("wiki_training",wiki[oldtail]),
                   ("domain_balanced_training",(pg*3+wiki)[oldtail])):
        v1=float(before@w); v2=float(after@w)
        risks[name]={"old":v1,"new":v2,"relative_change":v2/v1-1}
    details=export(p,{SHARDS[0]:{E+"weight":true[new_exact].cpu(),E+"basis":basis.cpu(),E+"gain":gain[remaining].cpu()},
                      SHARDS[1]:{"layout":structure.cpu(),"parents":new_parents.contiguous().cpu()},
                      SHARDS[2]:{E+"coefficients":coef.cpu()}})
    with safe_open(OUT/SHARDS[0],framework="pt",device=str(device)) as f:
        if not torch.equal(f.get_tensor(E+"weight")[structure[restored].long()].view(torch.int16),
                           true[restored].view(torch.int16)):
            raise ValueError("Restored frequent IDs failed bitwise physical exactness")
    out={"protocol_sha256":shared.sha256(LOCK),"physical_artifact":details,"true_input_reference_metric":risks,
         "fitting_seconds":monotonic()-start,"new_teacher_body_forwards":0,"new_student_body_forwards":0,
         "actual_parameters":p["parameters"],"old_basis_rows_preserved_bitwise":p["rank"],
         "all_still_compressed_ancestor_IDs_and_BF16_gains_preserved":True}
    seal(proof,out)
    print("Actual native 32B exposure reallocation exported",out,flush=True)
    return out


def generate_same(model, ids):
    from transformers import GenerationConfig
    dev=model.get_input_embeddings().weight.device
    ids=torch.tensor([ids],device=dev)
    options=GenerationConfig(max_new_tokens=4,eos_token_id=None,pad_token_id=0,do_sample=False,use_cache=True)
    normal=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=options)[0,ids.size(1):].tolist()
    replay=ids
    for _ in range(4):
        state=model(input_ids=replay,attention_mask=torch.ones_like(replay),logits_to_keep=1,use_cache=False).logits
        replay=torch.cat((replay,state[:, -1].argmax(-1,keepdim=True)),1)
    return {"input_ids":ids[0].tolist(),"cached":normal,"uncached":replay[0,ids.size(1):].tolist(),
            "complete_native_IDs":int(state.shape[-1])}


@torch.inference_mode()
def parent_witness(p,devices):
    path=REPORT/"parent_generation.json"
    model=base.load_standalone(Path(p["anchor_folder"]),[str(d) for d in devices],p["split_at"])
    common_ids=[1,2,*p["old_mask"][:3],42]
    chosen_ids=[1,2,*p["exposure"]["restored_teacher_ids"][:3],*p["mask"][:3],42]
    with shared.olmo_layer_rope(model):
        observations={name:generate_same(model,ids) for name,ids in (("old_probe",common_ids),("real_restored_and_tail",chosen_ids))}
    if any(x["complete_native_IDs"]!=p["vocab_size"] for x in observations.values()):
        raise ValueError("Native parent smoke test lost original vocabulary shape")
    seal(path,{"comparability":"Same native prompts for control and actual candidate; generation is diagnostic.",
               "original_native_model_parameters":sum(t.numel() for t in model.parameters()),"observations":observations})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Real native parent smoke completed",observations,flush=True)


@torch.inference_mode()
def score(p,proof,devices):
    from open_olmo32b_vocab_branch import load_bundle
    tokenizer=Tokenizer.from_file(str(Path(p["anchor_folder"])/"tokenizer.json"))
    receipt=proof["physical_artifact"]
    checked(Path(receipt["folder"])/MANIFEST,receipt["physical_manifest_sha256"])
    model=load_bundle(receipt["folder"],devices)
    previous=Path(p["old_score_folder"])
    reference=base.read(previous/"development.json")
    previous_generation=base.read(previous/"generation.json")
    ids0=[1,2,*p["old_mask"][:3],42]
    ids1=[1,2,*p["exposure"]["restored_teacher_ids"][:3],*p["mask"][:3],42]
    with shared.olmo_layer_rope(model):
        outputs={key:generate_same(model,ids) for key,ids in (("old_probe",ids0),("real_restored_and_tail",ids1))}
        for x in outputs.values():
            if x["cached"]!=x["uncached"] or x["complete_native_IDs"]!=p["vocab_size"]:
                raise ValueError("Reloading rank-reallocated vocab lost native cache parity")
        seal(REPORT/"native_generation.json",{"construction_sha256":shared.sha256(REPORT/"construction.json"),
             "candidate":outputs,"original_same_probe":previous_generation,
             "candidate_physical_parameters":sum(t.numel() for t in model.parameters())})
        print("Independent same-directory candidate generation",outputs,flush=True)
        with patch.object(shared,"REPORT",REPORT):
            dev=shared.evaluate(model,tokenizer,p["development"],ROLE,"development")
        for name, rec in reference.items():
            checked(previous/"development"/f"{name}.jsonl",rec["scores_sha256"])
        direct={name:shared.compare(previous/"development"/f"{name}.jsonl",REPORT/ROLE/"development"/f"{name}.jsonl")
                for name in dev}
        fresh_input={"fresh":p["old_fresh_records"]}
        with patch.object(branch,"REPORT",REPORT):
            branch.fresh_results(model,fresh_input,ROLE)
        scorefile=REPORT/ROLE/"fresh_c4.jsonl"
        f_new=shared.compare(branch.REPORT/"teacher/fresh_c4.jsonl",scorefile)
        f_old=shared.compare(branch.REPORT/"teacher/fresh_c4.jsonl",previous/"fresh_c4.jsonl")
        fresh_direct=shared.compare(previous/"fresh_c4.jsonl",scorefile)
        decision=all(row["passes_2pct"] for row in dev.values()) and f_new["paired_ratio_95ci"][1]<=1.02
        outcome={"protocol_sha256":shared.sha256(LOCK),"construction_sha256":shared.sha256(REPORT/"construction.json"),
                 "development":dev,"original_shared_development":reference,"paired_vs_shared":direct,
                 "fresh_C4_vs_teacher":f_new,"original_shared_fresh_C4_vs_teacher":f_old,
                 "fresh_C4_vs_shared":fresh_direct,"admitted_original_holdouts":decision,
                 "fresh_scores_sha256":shared.sha256(scorefile),"observed_native_generation_parity":True}
        seal(REPORT/"development_result.json",outcome)
        print("Real 32B matched reallocated development decision",outcome,flush=True)
        if decision:
            with patch.object(shared,"REPORT",REPORT):
                hold=shared.evaluate(model,tokenizer,p["development"],ROLE,"holdout")
            seal(REPORT/"holdout_result.json",{"parent_development_result_sha256":shared.sha256(REPORT/"development_result.json"),
                  "passed_every_original_holdout":all(x["passes_2pct"] for x in hold.values()),"holdout":hold})
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("--devices",nargs=2,type=int,default=(0,6))
    args=parser.parse_args()
    torch.set_num_threads(8)
    p=freeze()
    if args.stage=="run":
        if len(set(args.devices))!=2:
            parser.error("Two independent GPU leases are required")
        devices=[torch.device(f"cuda:{i}") for i in args.devices]
        with ExitStack() as stack:
            for i in sorted(args.devices):
                lock=stack.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            proof=build(p,devices[0])
            torch.cuda.empty_cache()
            if not (REPORT/"parent_generation.json").exists():
                parent_witness(p,devices)
            score(p,proof,devices)
