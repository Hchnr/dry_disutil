"""Run the frozen group bias with an ordinary Qwen2 generation entrypoint."""

from pathlib import Path
import argparse
import fcntl
import shutil

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList

from scripts import fit_qwen05_cross_tokenizer_group_bias as trial
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify


class StaticVocabularyGroupBias(LogitsProcessor):
    """Add preloaded BF16 intercepts by fixed vocabulary row ID."""

    def __init__(self, path, device):
        manifest = trial.READ(path/"deployment.json")
        verify(path/"group_ids.u8",manifest["group_id_sha256"])
        verify(path/"bias.safetensors",manifest["bias_sha256"])
        groups = torch.tensor(list((path/"group_ids.u8").read_bytes()),dtype=torch.long,device=device)
        weights = load_file(path/"bias.safetensors")["all_group"].to(device)
        if groups.numel()!=manifest["output_vocabulary_rows"] or weights.dtype!=torch.bfloat16:
            raise ValueError("Broken constant output group metadata or intercept storage")
        self.group_ids=groups
        self.offsets=weights
        self.vocabulary_offsets=weights[groups]

    def __call__(self,input_ids,scores):
        if scores.shape[-1]!=self.vocabulary_offsets.numel():
            raise ValueError("Static offsets and native output vocabulary differ")
        return scores.float()+self.vocabulary_offsets.float()


def export():
    root,work=trial.ROOT,trial.WORK
    p,fit,g=[trial.READ(root/name)for name in ("protocol.json","fit.json","groups.json")]
    verify(root/"protocol.json",fit["protocol_sha256"])
    verify(root/"protocol.json",g["protocol_sha256"])
    bias_path=Path(fit["quantized_offsets_path"])
    grp_path=Path(g["static_group_lookup_path"])
    verify(bias_path,fit["quantized_offsets_sha256"])
    verify(grp_path,g["static_group_lookup_sha256"])
    output=work/"deployment"
    output.mkdir(parents=True,exist_ok=True)
    target=output/"bias.safetensors"
    actual=load_file(bias_path)["all_group"]
    if not target.exists():
        save_file({"all_group":actual},target)
    if not torch.equal(load_file(target)["all_group"].view(torch.int16),actual.view(torch.int16)):
        raise ValueError("Deployed positive study differs from the quantized fitted offsets")
    shutil.copyfile(grp_path,output/"group_ids.u8")
    manifest={"protocol_sha256":sha(root/"protocol.json"),"fit_sha256":sha(root/"fit.json"),
              "anchor":p["anchor"],"output_vocabulary_rows":49152,
              "base_parameters":p["anchor"]["parameters"],"new_fitted_scalars":19,
              "stored_bf16_scalars":20,"bias_payload_bytes":40,
              "bias_file_bytes":target.stat().st_size,"metadata_payload_bytes":(output/"group_ids.u8").stat().st_size,
              "group_id_sha256":sha(output/"group_ids.u8"),"bias_sha256":sha(target)}
    trial.SEAL(output/"deployment.json",manifest)
    trial.SEAL(root/"deployment.json",manifest | {"path":str(output)})
    return output,manifest


@torch.inference_mode()
def run(index):
    path,manifest=export()
    device=f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        anchor=Path(manifest["anchor"]["path"])
        verify(anchor/"model.safetensors",manifest["anchor"]["model_sha256"])
        model=load_checkpoint(anchor,device)
        token=AutoTokenizer.from_pretrained(anchor,local_files_only=True)
        proc=StaticVocabularyGroupBias(path,device)
        examples=("The leaves turned yellow at the end of autumn.", "傍晚，街上亮起了路灯。")
        results=[]
        for text in examples:
            inputs=token(text,add_special_tokens=False,return_tensors="pt").input_ids.to(device)
            seq=torch.cat((inputs.new_zeros((1,1)),inputs),dim=1)
            raw=model(seq,logits_to_keep=1,use_cache=False).logits[0,0].float()
            actual=proc(seq,raw).log_softmax(-1)
            exact_sum=torch.stack([raw[proc.group_ids==j].logsumexp(-1)for j in range(len(proc.offsets))])
            reconstructed=raw+proc.vocabulary_offsets.float()
            log_p=reconstructed-(exact_sum+proc.offsets.float()).logsumexp(-1)
            discrepancy=float((actual-log_p).abs().max())
            generate=model.generate(seq,attention_mask=torch.ones_like(seq),max_new_tokens=3,
                do_sample=False,logits_processor=LogitsProcessorList([proc]),return_dict_in_generate=True,
                output_scores=True,pad_token_id=0)
            if discrepancy>5e-6 or int(generate.sequences[0,seq.shape[1]])!=int(actual.argmax()):
                raise ValueError("Persistent output intercepts diverge from the fitted full-softmax algebra")
            results.append({"synthetic_prompt":text,"prompt_ids":seq[0].tolist(),"logit_shape":list(actual.shape),
                "full_softmax_vs_group_reconstruction_max_abs_delta":discrepancy,
                "normal_generate_continuation_ids":generate.sequences[0,seq.shape[1]:].tolist()})
    trial.SEAL(trial.ROOT/"deployment_probe.json",{"artifact_sha256":sha(trial.ROOT/"deployment.json"),
           "probes":results,"heldout_documents_accessed":0})
    print("grouped-bias deployment probe",sha(trial.ROOT/"deployment_probe.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,default=5)
    arg=p.parse_args()
    torch.set_num_threads(4)
    run(arg.gpu)
