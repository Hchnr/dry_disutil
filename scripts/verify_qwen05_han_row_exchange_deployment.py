"""Independently reload the fixed-budget Qwen/Smol Han overlay for native generation."""

import argparse
import fcntl
from pathlib import Path

import torch

from scripts import eval_qwen05_han_bpe_row_exchange as trial
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify


def decode_generation(tok, ids, skip_special_tokens=True):
    control = tok.graphs["original"].get_added_tokens_decoder()
    chunks = []
    for i in ids:
        if i in control:
            if not skip_special_tokens or not control[i].special:
                chunks.append(control[i].content.encode("utf-8"))
        else:
            chunks.append(tok.physical_bytes[i])
    return b"".join(chunks).decode("utf-8",errors="replace")


@torch.inference_mode()
def run(gpu):
    source=trial.ROOT
    records=trial.read(source/"artifacts.json")
    verify(trial.LOCK,records["plan_sha256"])
    asset=records["students"]["direct"]
    root=Path(asset["path"])
    for file,key in (("model.safetensors","model_sha256"),("row_exchange.json","row_exchange_sha256"),
                     ("original_graph.json","original_graph_sha256"),("promoted_graph.json","promoted_graph_sha256")):
        verify(root/file,asset[key])
    tokenizer=trial.HanExchangeBPE(root)
    info=tokenizer.metadata
    vocab=set(range(asset["vocab_size"]))
    reused={x["physical_id"] for x in info["replacement_rows"]}
    tests=("The model keeps both the prompt and its original bytes.", "中国文学记录了城市和乡村的发展。")
    results=[]
    device=f"cuda:{gpu}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        model=load_checkpoint(root,device)
        a,b=model.get_input_embeddings().weight,model.get_output_embeddings().weight
        if a is not b or a.dtype!=torch.bfloat16 or sum(w.numel() for w in model.parameters())!=asset["parameters"]:
            raise ValueError("Native disk loader must retain tied BF16 weights and the exact parameter count")
        for text in tests:
            native=tokenizer.encode(text,False)
            lifted=tokenizer.encode(text,True)
            if tokenizer.decode(native)!=text or tokenizer.decode(lifted)!=text or set(native)&reused or not set(lifted).issubset(vocab):
                raise ValueError("Tokenizer cannot deploy with its persisted visible coordinates")
            seq=torch.tensor([[asset["boundary_id"],*lifted]],device=device)
            native_logits=model(seq,logits_to_keep=1,use_cache=False).logits[:,0]
            pre=model(seq[:,:-1],logits_to_keep=1,use_cache=True)
            tail=model(seq[:,-1:],logits_to_keep=1,use_cache=True,past_key_values=pre.past_key_values).logits[:,0]
            generated=model.generate(seq,attention_mask=torch.ones_like(seq),max_new_tokens=4,do_sample=False,
                                     return_dict_in_generate=True,output_scores=True,pad_token_id=0)
            ids=generated.sequences[0,seq.shape[1]:].tolist()
            if (list(native_logits.shape)!=[1,asset["vocab_size"]] or not set(ids).issubset(vocab)
                    or not bool(torch.isfinite(native_logits).all()) or not torch.equal(native_logits.argmax(-1),tail.argmax(-1))
                    or ids[0]!=int(native_logits.argmax(-1))):
                raise ValueError("Native logits or cached/generation coordinates differ")
            results.append({"synthetic_prompt":text,"enabled_input_ids":lifted,"disabled_input_ids":native,
                            "native_logit_shape":list(native_logits.shape),"cached_max_abs_logit_delta":float((native_logits-tail).abs().max()),
                            "continuation_ids":ids,"decoded_continuation":decode_generation(tokenizer,ids)})
    trial.seal(source/"deployment_probe.json",{"artifacts_sha256":sha(source/"artifacts.json"),"direct":asset,
               "ordinary_generate_probes":results,"heldout_forward_calls":0,
               "shared_input_output_parameter":True,"actual_named_parameter_count":asset["parameters"]})
    print("Han row exchange deploy probe",sha(source/"deployment_probe.json"),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--gpu",type=int,default=5)
    args=a.parse_args()
    torch.set_num_threads(4)
    run(args.gpu)
