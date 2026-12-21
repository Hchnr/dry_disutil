"""Compare two FFN128 masks on identical dense directional activations."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import score_fused_qk_ffn_balanced as previous
from scripts.ifeval_run import sha, verify
from scripts.ifeval_rollout_margin import load_model
from scripts.math_code_readiness import read_json

ROOT = previous.DIR
SOURCE = ROOT.parent / "math_delta_path_qk_energy_calibration" / "protocol.json"
LOCK = ROOT / "mechanism_protocol.json"
OUTPUT = ROOT / "mechanism.json"
MASKS = {"diagonal":previous.OLD_RECEIPT, "balanced":ROOT/"mapping.json"}
FIELDS = ("channel_h2","removed_pre_fp32","native_pre_bf16","post_rms_bf16","after_residual_bf16")
SCORE_SHA256 = "bbbe353cf53ee92374282e9e16c4e7ac07f8541b9bfa9d01d0fa9c5a4e9ff135"


def freeze():
    verify(previous.RESULT,SCORE_SHA256)
    data = read_json(SOURCE)
    probes = data["mechanism_only"]
    if len(probes)!=10 or sum(len(x["tokens"]) for x in probes)!=1747:
        raise ValueError("Expected the existing ten-case held-aside mechanism replay")
    dense = previous.SOURCE / "fusion.json"
    for mode, control in MASKS.items():
        m = read_json(control)
        if m["parameters"]!=previous.COUNT:
            raise ValueError(f"Wrong physical student: {mode}")
    fixed = previous.seal(LOCK,{
        "source_files":{str(path):sha(path) for path in (Path(__file__),SOURCE,previous.RESULT,dense,*MASKS.values(),
            Path("src/drydistill/olmo_rope.py"),Path("scripts/ifeval_rollout_margin.py"))},
        "dense_checkpoint_sha256":sha(dense),"masks":{r:str(p) for r,p in MASKS.items()},
        "frozen_prompt_positions":[{"id":r["id"],"task":r["task"],"positions":len(r["tokens"])} for r in probes],
        "input_tokens":1747,"scope":"All tokens from the existing separate mechanism-only replay. None were used "
                     "by either zero-data FFN128 mask construction. Measure original dense directional layer states "
                     "with native layered RoPE and no cache. No model updates, no replacement hooks, fresh performance selection or backward.",
        "definitions": {
          "channel_h2":"Squared activation mass on deleted columns divided by complete native SwiGLU mass.",
          "removed_pre_fp32":"Squared contribution of removed columns using the same dense down weights and identical BF16 h, "
                             "computed with FP32, divided by the complete FP32 contribution.",
          "native_pre_bf16":"Squared difference between the native dense down_proj and BF16 down_proj of the actual retained "
                            "columns in source order, divided by the dense native output energy.",
          "post_rms_bf16":"Apply the original post-FFN RMSNorm to both BF16 branch outputs at the original position. "
                         "Divide squared difference by squared energy of the dense normalized branch.",
          "after_residual_bf16":"Apply the original additive BF16 residual after post-FFN RMSNorm. "
                               "Divide the squared difference by squared dense residual-plus-branch energy.",
        },
        "aggregation":"For each layer and domain pool denominators and numerators across its exact positions. "
                      "Report per-layer ratios, 32-layer medians, quartiles, worst layer, max paired gap, and four 8-layer bands.",
    })
    return fixed,probes,read_json(dense)


def sumsq(x):
    return float(x.float().square().sum(dtype=torch.float64))


def scope_summary(traces, names):
    layers = []
    for i,layer in enumerate(traces):
        result = {}
        for role in MASKS:
            result[role] = {}
            for metric in FIELDS:
                top = sum(layer[key][role][metric][0] for key in names)
                bottom = sum(layer[key][role][metric][1] for key in names)
                if not np.isfinite(top) or not np.isfinite(bottom) or bottom<=0:
                    raise ValueError(f"Invalid perturbation statistic for layer {i+1}")
                result[role][metric] = 100*top/bottom
        layers.append({"layer":i+1,"percent":result})
    aggregate = {}
    for metric in FIELDS:
        balance = [l["percent"]["balanced"][metric] for l in layers]
        diagonal = [l["percent"]["diagonal"][metric] for l in layers]
        gap = [x-y for x,y in zip(balance,diagonal,strict=True)]
        values = dict(zip(MASKS, (diagonal,balance), strict=True))
        grouped = []
        for j in range(0,32,8):
            grouped.append({"layers":[j+1,j+8],
                            **{r: float(np.median(data[j:j+8])) for r,data in values.items()},
                            "balanced_minus_diagonal_pp":float(np.median(gap[j:j+8]))})
        aggregate[metric] = {
            **{r:{"median_layer_percent":float(np.median(data)),"layer_25_to_75_percent":np.percentile(data,[25,75]).tolist(),
                  "worst_layer":int(np.argmax(data))+1,"worst_percent":max(data)} for r,data in values.items()},
            "balanced_worse_layers":sum(x>0 for x in gap),
            "median_paired_gap_pp":float(np.median(gap)),
            "largest_paired_gap_pp":max(gap),"largest_gap_layer":int(np.argmax(gap))+1,
            "by_layer_band":grouped,
        }
    return {"positions":sum(traces[0][k]["tokens"] for k in names),"layers":layers,"summary":aggregate}


@torch.inference_mode()
def run(device):
    plan,probes,manifest=freeze()
    for name,digest in (manifest["shards"]|manifest["extra_files"]).items():
        verify(previous.SOURCE/name,digest)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    native=load_model(previous.SOURCE,device)
    if sum(p.numel() for p in native.parameters())!=previous.ORIGINAL:
        raise ValueError("The dense native directional checkpoint has the wrong parameter count")
    width=native.config.intermediate_size
    selections={}
    for role,file in MASKS.items():
        info=read_json(file)
        field=info["ffn"] if role=="diagonal" else info["layers"]
        selections[role]=[sorted(r["removed"]) for r in field]
    if width!=11008 or any(len(x)!=32 or any(len(dict.fromkeys(y))!=128 for y in x) for x in selections.values()):
        raise ValueError("The local audit only supports the original physical FFN128 masks")
    data=[{} for _ in native.model.layers]
    current={}
    for name,record in enumerate(probes):
        current.update(record)
        with ExitStack() as hooks:
            for i,layer in enumerate(native.model.layers):
                indexes={}
                for role in MASKS:
                    cut=torch.tensor(selections[role][i],device=device)
                    remaining=torch.ones(width,dtype=torch.bool,device=device)
                    remaining[cut]=False
                    indexes[role]=(cut,remaining.nonzero().flatten())
                saved={}

                def residual_hook(_, args, stash=saved):
                    stash["residual"]=args[0]

                def collect(module,args,output,*,l=layer,layer_id=i,indices=indexes,stash=saved):
                    h=args[0]
                    m=h.float()
                    source=module.weight
                    dense_fp32=F.linear(m, source.float())
                    pre=output
                    post=l.post_feedforward_layernorm(pre)
                    full=stash["residual"]+post
                    norms=dict(zip(FIELDS,(sumsq(m),sumsq(dense_fp32),sumsq(pre),sumsq(post),sumsq(full)),strict=True))
                    results={"tokens":h.shape[1]}
                    for role,(cut,keep) in indices.items():
                        dropped=m.index_select(-1,cut)
                        removed=F.linear(dropped,source.index_select(1,cut).float())
                        replacement=F.linear(h.index_select(-1,keep),source.index_select(1,keep))
                        updated=l.post_feedforward_layernorm(replacement)
                        downstream=stash["residual"]+updated
                        error=(sumsq(dropped),sumsq(removed),sumsq(replacement.float()-pre.float()),
                               sumsq(updated.float()-post.float()),sumsq(downstream.float()-full.float()))
                        results[role]={key:[value,norms[key]] for key,value in zip(FIELDS,error,strict=True)}
                    data[layer_id][current["id"]]=results

                hooks.callback(layer.mlp.register_forward_pre_hook(residual_hook).remove)
                hooks.callback(layer.mlp.down_proj.register_forward_hook(collect).remove)
            with olmo_layer_rope(native):
                native.model(torch.tensor([record["tokens"]],device=device), use_cache=False)
        if any(record["id"] not in x for x in data):
            raise ValueError("One or more actual dense FFN activations were not observed")
        print("observed dense state",name+1,record["id"],record["task"],len(record["tokens"]),flush=True)
    result={}
    for name,task in (("all",None),("math","gsm_diag"),("programs","mbpp_diag")):
        ids=[r["id"] for r in probes if task is None or r["task"]==task]
        result[name]=scope_summary(data,ids)
    payload={"mechanism_protocol_sha256":sha(LOCK),"forward_calls":len(probes),"input_tokens":1747,
             "original_runtime_parameters":previous.ORIGINAL,"scopes":result,"per_document_by_layer":data}
    previous.seal(OUTPUT,payload)
    print("mechanism audit complete",sha(OUTPUT),flush=True)
    for name,obj in result.items():
        for k,a in obj["summary"].items():
            print(name,k,a["diagonal"]["median_layer_percent"],a["balanced"]["median_layer_percent"],
                  a["balanced_worse_layers"],a["largest_gap_layer"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",default="cuda:3")
    args=cli.parse_args()
    torch.set_num_threads(4)
    run(torch.device(args.device))
