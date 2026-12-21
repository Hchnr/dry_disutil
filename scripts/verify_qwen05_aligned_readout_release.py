"""Deploy only the primary conditional readout, with no teacher or ablation tensors."""

import argparse
import fcntl
from pathlib import Path
import shutil

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from scripts import fit_qwen05_aligned_byte_prefix_readout as study
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.verify_qwen05_han_row_exchange_deployment import decode_generation


def export():
    r=study.read(study.ROOT/"deployment.json")
    verify(study.LOCK,r["protocol_sha256"])
    old=Path(r["path"])
    verify(old/"prefix_readout.safetensors",r["tensor_sha256"])
    verify(old/"groups.u16",r["group_sha256"])
    source=load_file(old/"prefix_readout.safetensors")
    names=("basis","center","scale","conditional_teacher")
    folder=study.WORK/"primary_release"
    folder.mkdir(parents=True,exist_ok=True)
    weights=folder/"conditional_readout.safetensors"
    if not weights.exists():
        save_file({k:source[k]for k in names},weights)
    shared=load_file(weights)
    if set(shared)!=set(names)or any(not torch.equal(shared[k].view(torch.int16),source[k].view(torch.int16))for k in names):
        raise ValueError("The primary-only stored tensors diverged from the fitted model")
    assets=("config.json","generation_config.json","model.safetensors","groups.u16",*r["student"]["graphs_sha256"])
    kept={}
    for name in assets:
        if not(folder/name).exists():
            shutil.copy2(old/name,folder/name)
        verify(folder/name,sha(old/name))
        kept[name]=sha(old/name)
    rec={"source_receipt_sha256":sha(study.ROOT/"deployment.json"),
         "rebuilt_sidecar_sha256":sha(weights),"physical_base_parameters":r["baseline_parameters"],
         "data_derived_BF16_values":sum(x.numel()for x in shared.values()),"data_derived_tensor_payload_bytes":sum(x.numel()*x.element_size()for x in shared.values()),
         "serialized_sidecar_file_bytes":weights.stat().st_size,"static_group_lookup_bytes":(folder/"groups.u16").stat().st_size,
         "component_sha256":kept,"requires_teacher_at_inference":False,"contains_no_control_readout_weights":True}
    study.seal(folder/"deployment_manifest.json",rec)
    study.seal(study.ROOT/"primary_release_receipt.json",rec|{"path":str(folder),"manifest_sha256":sha(folder/"deployment_manifest.json")})
    return folder


def load_primary_release(folder,device):
    r=study.read(folder/"deployment_manifest.json")
    for name,h in r["component_sha256"].items():
        verify(folder/name,h)
    verify(folder/"conditional_readout.safetensors",r["rebuilt_sidecar_sha256"])
    s=load_file(folder/"conditional_readout.safetensors",device=device)
    table=np.frombuffer((folder/"groups.u16").read_bytes(),dtype="<u2").astype(np.int64)
    model=load_checkpoint(folder,device)
    raw=model.get_output_embeddings()
    new=study.AlignedBytePrefixReadout(raw,torch.tensor(table,device=device),s["conditional_teacher"],
                                      s["basis"],s["center"],s["scale"]).eval()
    if new.weight is not model.get_input_embeddings().weight or sum(q.numel()for q in model.parameters())!=r["physical_base_parameters"]:
        raise ValueError("Base Qwen trained weights or vocabulary alias changed")
    model.set_output_embeddings(new)
    return model,study.han.HanExchangeBPE(folder)


@torch.inference_mode()
def run(gpu):
    folder=export()
    device=f"cuda:{gpu}"
    cases=("The wind is cold this morning.", "今天早上风很冷。", "الطقس بارد هذا الصباح.")
    res=[]
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        model,tok=load_primary_release(folder,device)
        head=model.get_output_embeddings()
        for text in cases:
            ids=tok.encode(text)
            if tok.decode(ids)!=text:
                raise ValueError("Deployed lexical assets cannot recover the synthetic probe bytes")
            q=torch.tensor([[0,*ids]],device=device)
            body=model.model(q,use_cache=False).last_hidden_state[:, -1:]
            direct=head(body)
            normal=model(q,use_cache=False,logits_to_keep=1).logits
            base=head.original(body)
            if not torch.equal(direct,normal)or not bool(torch.isfinite(normal).all()):
                raise ValueError("Physical conditional readout diverges from normal model forward")
            actual=model.generate(q,attention_mask=torch.ones_like(q),do_sample=False,max_new_tokens=4,pad_token_id=0,
                                  return_dict_in_generate=True,output_scores=True)
            ids_after=actual.sequences[0,q.shape[1]:].tolist()
            if ids_after[0]!=int(normal.argmax(-1)):
                raise ValueError("Primary-only generation does not use the calibrated output")
            res.append({"text":text,"ids":ids,"shape":list(normal.shape),"first_output_changed":base.argmax()!=normal.argmax(),
                        "ids_after":ids_after,"decoded_continuation":decode_generation(tok,ids_after),
                        "forward_and_direct_conditional_logits_exact":True,"max_abs_added_logit":float((normal-base).abs().max())})
        for a in res:
            a["first_output_changed"]=bool(a["first_output_changed"])
    study.seal(study.ROOT/"primary_release_probe.json",{"release_receipt_sha256":sha(study.ROOT/"primary_release_receipt.json"),
            "synthetic_probes":res,"teacher_forward_calls":0,"heldout_cases_used":0})
    print("standalone native conditional prefix readout",sha(study.ROOT/"primary_release_probe.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,default=5)
    a=p.parse_args()
    torch.set_num_threads(4)
    run(a.gpu)
