"""Store only positive representatives and reconstruct the exact signed Qwen tail codebook."""

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from transformers import AutoTokenizer

from scripts import eval_qwen05_broad_tail_codebook as broad
from scripts.ifeval_run import sha, verify

base=broad.base
ROOT=broad.ROOT/"lossless_pack"
OUT=broad.WORK/"lossless_pack"
MANIFEST="compact_codebook.json"
SIDE="compact_codebook.safetensors"


def expand(half):
    positive=half[:,:7]
    anchor=half[:,7:]
    return torch.cat((torch.zeros_like(anchor),positive,-positive,anchor),dim=1)


def publish():
    proof=ROOT/"construction.json"
    if proof.exists():
        old=base.read(proof)
        verify(broad.ROOT/"construction.json",old["broad_construction_sha256"])
        return old
    c=base.read(broad.ROOT/"construction.json")
    verify(broad.LOCK,c["protocol_sha256"])
    p=base.read(broad.sparse.ROOT/"construction.json")
    maximum=p["models"][broad.sparse.OUTPUT]["bytes"]
    root_receipts={}
    for name,v in c["models"].items():
        source=Path(v["path"])
        verify(source/broad.MANIFEST,v["manifest_sha256"])
        arrays=load_file(source/broad.SIDE)
        verify(source/broad.SIDE,v["files"][broad.SIDE])
        complete=arrays.pop("centers")
        half=torch.cat((complete[:,1:8],complete[:,15:16]),dim=1).contiguous()
        if not torch.equal(complete.view(torch.int16),expand(half).view(torch.int16)):
            raise ValueError("Frozen signed center arrays cannot be recovered bitwise")
        root_receipts[name]={"uncompressed_center_sha256":broad.sha256(complete.view(torch.int16).numpy().tobytes()).hexdigest(),
                             "unexpanded_original_bundle_sha256":v["manifest_sha256"]}
        folder=OUT/name
        folder.mkdir(parents=True,exist_ok=True)
        files={a:s for a,s in v["files"].items() if a!=broad.SIDE}
        for f,digest in files.items():
            if not (folder/f).exists():
                (folder/f).hardlink_to(source/f)
            verify(folder/f,digest)
        save_file(arrays|{"positive_and_mean":half},folder/SIDE)
        recovered=load_file(folder/SIDE)
        if (not all(torch.equal(recovered[k],x) for k,x in arrays.items())
                or not torch.equal(expand(recovered["positive_and_mean"]).view(torch.int16),complete.view(torch.int16))):
            raise ValueError("Decoded packed weights do not match all original checkpoint arrays")
        size=v["bytes"]-(source/broad.SIDE).stat().st_size+(folder/SIDE).stat().st_size
        if size>maximum:
            raise ValueError("Even the lossless compact artifact exceeds the immediate predecessor actual budget")
        physical={"bytes":size,"parameters":v["parameters"]-complete.numel()+half.numel(),"role":name,
                  "support_sha256":v["support_sha256"],"files":files|{SIDE:sha(folder/SIDE)}}
        base.seal(folder/MANIFEST,physical)
        root_receipts[name]|=physical|{"manifest_sha256":sha(folder/MANIFEST),"path":str(folder)}
    if len({v["bytes"] for v in root_receipts.values()})!=1:
        raise ValueError("Compact physical experiment controls disagree on actual bytes")
    ROOT.mkdir(parents=True,exist_ok=True)
    result={"broad_construction_sha256":sha(broad.ROOT/"construction.json"),"prior_sparse_exact_budget":maximum,
            "mode":"All code identities, BF16 tensors and int8 arrays expand bitwise. The sparse-prior byte cap counts actual weights and indices.",
            "models":root_receipts}
    base.seal(proof,result)
    print("Lossless codebook physically under stricter sparse cap",sha(proof),{k:v["bytes"] for k,v in root_receipts.items()},flush=True)
    return result


def load_compact(path,device):
    path=Path(path)
    m=base.read(path/MANIFEST)
    for n,h in m["files"].items():
        verify(path/n,h)
    values=load_file(path/SIDE,device=device)
    c=values["positive_and_mean"]
    if c.shape!=(2,8,2*broad.R) or c.dtype!=torch.bfloat16:
        raise ValueError("Portable positive codebook did not retain exact chosen physical extents")
    model=broad.mix.lex.load_lexical(path,device)
    model._sparse_source=str(path)
    group=broad.dual.support(path,broad.dual.GROUPED)
    if broad.dual.support_sha(group)!=m["support_sha256"]:
        raise ValueError("Fixed original logical vocabulary partition checksum changed")
    vec=broad.reconstruct_read(model,values|{"centers":expand(c)},group)
    model.set_output_embeddings(broad.BroadHead(model.lm_head,values,vec))
    if sum(p.numel() for p in model.parameters())!=m["parameters"]:
        raise ValueError("Native actual model parameter extents disagree with the exact budget")
    return model.eval()


@torch.inference_mode()
def verify_replay(proof,gpu):
    p=base.read(broad.LOCK); prior=base.read(broad.ROOT/"construction.json")
    raw_path=broad.ROOT/"per_document.json"
    result=base.read(broad.ROOT/"summary.json")
    verify(raw_path,result["raw_sha256"])
    dev=f"cuda:{gpu}"
    live=[]
    original=proof["models"][broad.CAUSAL]
    verify(Path(original["path"])/MANIFEST,original["manifest_sha256"])
    with broad.odds.parent.lease(gpu):
        model=load_compact(original["path"],dev)
        unpacked=broad.load_model(prior["models"][broad.CAUSAL]["path"],dev)
        t=AutoTokenizer.from_pretrained(original["path"],local_files_only=True)
        for name,rows in p["docs"].items():
            text=rows[0]["text"][:128]
            ids=t(text,return_tensors="pt",add_special_tokens=False).input_ids.to(dev)
            f=model(ids,use_cache=True)
            old=unpacked(ids,use_cache=True)
            if not torch.equal(f.logits,old.logits):
                raise ValueError("Native compact signed reconstruction differs at BF16 outputs")
            step=f.logits[:,-1:].argmax(-1)
            next_=model(step,past_key_values=f.past_key_values,use_cache=True)
            prev=unpacked(step,past_key_values=old.past_key_values,use_cache=True)
            g=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=2,do_sample=False)[0,ids.size(1):].tolist()
            if not torch.equal(next_.logits,prev.logits) or not g or g!=[int(step),int(next_.logits.argmax())][:len(g)]:
                raise ValueError("Cached Qwen path changed from the scored original artifact")
            live.append({"locale":name,"actual_unchanged_vocab_IDs":int(f.logits.shape[-1]),
                         "original_prefix_IDs":ids[0].tolist(),"generated":g,"BF16_prefill_and_step_exact":True})
        del unpacked
        docs=broad.transfer.rate.encodings({"models":p["models"],"docs":p["docs"]})
        label=torch.zeros(broad.V,dtype=torch.int8)
        paired_scores=broad.transfer.scriptwise.score(model,"teacher",docs,151643,label.numpy(),dev)
    original_scores=base.read(raw_path)["native_roles"][broad.CAUSAL]
    for name,x in paired_scores.items():
        for a,b in zip(x,original_scores[name],strict=True):
            if any(a[key]!=b[key] for key in ("id","bytes","tokens","nll")):
                raise ValueError("The entire independent evaluation did not replay exactly under lossless packing")
    raw={d:[{k:x[k] for k in ("id","bytes","tokens","nll")}for x in rows] for d,rows in paired_scores.items()}
    base.seal(ROOT/"replayed_causal_scores.json",raw)
    base.seal(ROOT/"native_probe.json",{"physical_construction_sha256":sha(ROOT/"construction.json"),"checks":live,
              "original_scoring_sha256":sha(raw_path),"replayed_scores_sha256":sha(ROOT/"replayed_causal_scores.json"),
              "actual_replayed_documents":sum(len(x) for x in raw.values()),"all_identical_document_NLL":True})
    print("Compacted complete-ID artifact independently replays every document",sha(ROOT/"native_probe.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("pack","verify"))
    p.add_argument("--gpu",type=int,default=5)
    a=p.parse_args()
    torch.set_num_threads(6)
    proof=publish()
    if a.stage=="verify":
        verify_replay(proof,a.gpu)
