"""Separate native interface, spectral truncation, and BF16 rounding for GQA V/O."""

import argparse
import csv
import fcntl
import gc
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen2.modeling_qwen2 import ALL_ATTENTION_FUNCTIONS

import score_qwen15b_value_coordinate_96 as experiment
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_gqa_value import CompactBiasedValues
from drydistill.value_compact import CompactOutput


REPORT = experiment.REPORT / "full_width_counterfactual"
READOUT, DEVICE, DIM, WIDTH = experiment.READOUT,experiment.DEVICE,experiment.DIM,experiment.WIDTH
HEADS, GROUPS, LAYERS = experiment.HEADS,experiment.GROUPS,experiment.LAYERS
read = experiment.read


def freeze():
    ref = experiment.REPORT
    observed = read(ref/"static_rank_transfer.json")
    plan = read(ref/"plan.json")
    fit = read(ref/"fit_schedule.json")
    _,original,_,_ = experiment.DEPTH.prior.calibration.inputs()
    former = {
        "new_blind_probe":experiment.history.qp.cohorts.sequence_inputs(plan["data"]["blind_probe"]),
        "original_probe":{(d,j+1):v for d,g in original.items() for j,v in enumerate(g["probe"])}
    }
    if observed["admitted_for_export"] or observed["fit_schedule_sha256"]!=sha256(ref/"fit_schedule.json"):
        raise ValueError("This fixed-pair audit expects the original negative spectral comparison")
    refs = (Path(__file__),Path(experiment.__file__),Path(experiment.spectral.__file__),Path(READOUT.__file__),
            Path("src/drydistill/qwen_gqa_value.py"),Path("src/drydistill/value_compact.py"),
            ref/"plan.json",ref/"fit_schedule.json",ref/"static_rank_transfer.json",ref/"same_width_weight_geometry.json",
            ref/"new_blind_probe_per_position.csv",ref/"original_probe_per_position.csv")
    rule = {"source_sha256":{str(p):sha256(p) for p in refs},"old_ranks":fit["value_ranks"],"new_ranks":[[128,128]]*28,
            "new_texts":0,"calibration_tokens":0,"only_replay_previously_scored_probes":True,
            "original_probe_target_counts":{k:sum(len(x)-1 for x in v.values()) for k,v in former.items()},
            "first_layer_dense_identical":True,
            "native_arms":["unchanged_all128_compact_interface","spectral_all128_native_bf16","spectral_old_96_native_bf16"],
            "precision_arms":["original_fp32_VO_and_sdpa","spectral_all128_f32_factors_f32_VO_and_sdpa",
                              "spectral_all128_bf16_factors_promoted_to_f32_VO_and_sdpa"],
            "precision_scope":"Both reference and transformed groups keep Q/K projection and RoPE native BF16. After that "
                              "all Q/K/V arrays are cast to FP32 for the original HF causal SDPA wrapper. Value and output "
                              "matmuls occur in FP32; reduce output to BF16 before the original residual. Use no KV cache. "
                              "Language-head logits and comparison procedures remain BF16 and original full-vocabulary.",
            "no_alteration":"No fit, reselection, gate change, new export, or promotion. All initial full-width transforms "
                            "must reconstruct the original per-query-head affine operator in FP64 and the old retained "
                            "BF16 spectral factors at the matching rank before scoring."}
    REPORT.mkdir(exist_ok=True)
    p = REPORT/"plan.json"
    if p.exists() and read(p)!=rule:
        raise ValueError("Frozen matched GQA mechanism diagnosis changed")
    if not p.exists():
        save(p,rule)
    return rule,former,fit


def compose(v,b,output):
    return (torch.cat(v).contiguous(),torch.cat(b).contiguous(),
            torch.cat([o.permute(1,0,2).reshape(WIDTH,-1) for o in output],dim=1).contiguous())


@torch.inference_mode()
def independent_algebra(old_v,old_b,old_o,new_v,new_b,new_o,gain,x):
    # x is deliberately shared across groups while artificial causal weights
    # vary across all six query heads, independently from the production loader.
    bias_before = old_o@old_b
    bias_after = new_o@new_b
    V = old_v*gain
    V2 = new_v*gain
    energy = (old_o.transpose(1,2)@old_o)*(V@V.T)
    error_v = (old_o@V - new_o@V2).norm(dim=(1,2))/(energy.sum(dim=(1,2)).clamp_min(1e-30)).sqrt()
    y0 = x@old_v.T+old_b
    y1 = x@new_v.T+new_b
    q = torch.arange(len(x),device=DEVICE)
    h = torch.arange(HEADS,device=DEVICE)
    factors = (.07*(h[:,None,None]+1)*(q[None,:,None]+1)*(q[None,None,:]+.5)).sin().double()
    causal = (q[:,None]>=q[None,:])
    probability = factors.masked_fill(~causal[None],-torch.inf).softmax(-1)
    p0 = probability @ y0 @ old_o.transpose(1,2)
    p1 = probability @ y1 @ new_o.transpose(1,2)
    return float(error_v.max()),float((bias_before-bias_after).abs().max()),float((p0-p1).abs().max())


@torch.inference_mode()
def factors(source, fixed):
    old_rank, old_arms = experiment.values_weights(source,fixed)
    known = old_arms["same_rank_weight_spectral"]
    plain, transformed16, transformed32, seen = [],[],[],[]
    rng = torch.Generator(device=DEVICE).manual_seed(621759)
    x = torch.randn((9,WIDTH),device=DEVICE,dtype=torch.float64,generator=rng)
    for layer,(v,b,o,gain) in enumerate(source):
        baseline = compose(list(v),list(b),list(o))
        plain.append(baseline)
        if layer==0:
            transformed16.append(baseline)
            transformed32.append(tuple(t.float() for t in baseline))
            continue
        narrow_v,narrow_b,narrow_o = known[layer]
        a,c,d = [],[],[]
        offset = 0
        for group, width in enumerate(old_rank[layer]):
            V,B = v[group].double(),b[group].double()
            O = o[group].reshape(HEADS*WIDTH,DIM).double()
            project,recover,_ = experiment.spectral.basis(V,B,O,gain.double())
            w,z,y = project@V,project@B,O@recover
            size = (w.square().sum(1)+z.square()).clamp_min(1e-30).sqrt()
            scale = (y.norm(dim=0).clamp_min(1e-20)/size).sqrt()
            w,z,y = w*scale[:,None],z*scale,y/scale
            affine = independent_algebra(V,B,O.reshape(HEADS,WIDTH,DIM),w,z,y.reshape(HEADS,WIDTH,DIM),gain.double(),x)
            paired_output = y.reshape(HEADS,WIDTH,DIM)[:,:,:width].transpose(0,1).reshape(WIDTH,HEADS*width)
            exact = (torch.equal(w[:width].bfloat16(),narrow_v[offset:offset+width])
                         and torch.equal(z[:width].bfloat16(),narrow_b[offset:offset+width])
                         and torch.equal(paired_output.bfloat16(),narrow_o[:,offset*HEADS:(offset+width)*HEADS]))
            if not exact or max(affine)>1e-8:
                raise ValueError(f"Layer {layer+1} group {group+1} fails independent affine or exact BF16 truncated alignment: {affine}, {exact}")
            seen.append({"layer":layer+1,"KV_group":group+1,"query_heads":[group*HEADS+h+1 for h in range(HEADS)],
                         "archived_rank":width,"old_truncated_prefix_exact":exact,
                         "fp64_max_per_head_relative_rms_operator_residual":affine[0],"fp64_max_bias_difference":affine[1],
                         "fp64_max_explicit_causal_head_difference":affine[2]})
            a.append(w)
            c.append(z)
            d.append(y.reshape(HEADS,WIDTH,DIM))
            offset += width
        full = compose(a,c,d)
        transformed16.append(tuple(t.bfloat16() for t in full))
        transformed32.append(tuple(t.float() for t in full))
    return plain,transformed16,transformed32,old_rank,known,seen


class ProjectFP32(nn.Linear):
    def __init__(self, weight, bias=None, output_bf16=False):
        super().__init__(weight.shape[1],weight.shape[0],bias=bias is not None,device="meta")
        self.weight = nn.Parameter(weight.float(),requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias.float(),requires_grad=False)
        self.output_bf16 = output_bf16

    def forward(self, x):
        y = F.linear(x.float(),self.weight,self.bias)
        return y.bfloat16() if self.output_bf16 else y


@torch.inference_mode()
def set_native(model, weights, ranks):
    # Force the unchanged-width test through the same actual pack/unpack classes.
    for i,(layer, (v,b,o), r) in enumerate(zip(model.model.layers,weights,ranks,strict=True)):
        if i==0:
            continue
        a = layer.self_attn
        q_ranks = [w for w in r for _ in range(HEADS)]
        a.v_proj = CompactBiasedValues(WIDTH,r,DIM,device=DEVICE,dtype=torch.bfloat16).to(DEVICE)
        a.o_proj = CompactOutput(WIDTH,q_ranks,DIM,device=DEVICE,dtype=torch.bfloat16).to(DEVICE)
        a.v_proj.weight = nn.Parameter(v,requires_grad=False)
        a.v_proj.bias = nn.Parameter(b,requires_grad=False)
        a.o_proj.weight = nn.Parameter(o,requires_grad=False)


@torch.inference_mode()
def set_fp32(model,weights):
    for i,(layer,(v,b,o)) in enumerate(zip(model.model.layers,weights,strict=True)):
        if i==0:
            continue
        layer.self_attn.v_proj = ProjectFP32(v,b)
        layer.self_attn.o_proj = ProjectFP32(o,output_bf16=True)


def precision_dispatch():
    original = ALL_ATTENTION_FUNCTIONS.get_interface
    def dispatch(name,*other,**kwargs):
        fn = original(name,*other,**kwargs)
        if name!="sdpa":
            raise ValueError("Expected same original native SDPA attention policy")
        def wrapper(module,query,key,value,attention_mask,*extra,**opts):
            if module.layer_idx>0:
                if value.dtype!=torch.float32:
                    raise ValueError("The paired precision lanes must retain FP32 value projections")
                query,key = query.float(),key.float()
                if attention_mask is not None and attention_mask.is_floating_point():
                    attention_mask = attention_mask.float()
            return fn(module,query,key,value,attention_mask,*extra,**opts)
        return wrapper
    return patch.object(ALL_ATTENTION_FUNCTIONS,"get_interface",dispatch)


def describe(sequences,raw):
    metrics = experiment.history.qp.cohorts.by_domain(sequences,raw)
    vals = {}
    for tag in raw:
        domains = {d:v[tag] for d,v in metrics.items()}
        vals[tag] = {"domain":domains,"equal_domain_macro_nll_delta":mean(d["delta_nll_vs_qualified"] for d in domains.values()),
                     "equal_domain_macro_full_softmax_KL":mean(d["anchor_softmax_kl_mean"] for d in domains.values()),
                     "max_domain_full_softmax_KL":max(d["anchor_softmax_kl_mean"] for d in domains.values())}
    return vals


def compare_replay(scope,rows):
    old = experiment.REPORT/f"{scope}_per_position.csv"
    fields = ("domain","probe_document_one_indexed","input_position_zero_indexed","input_id","target_id")
    numbers = ("nll","reference_nll","kl_reference_to_candidate_nats","final_hidden_sq_error","final_reference_hidden_sq_norm")
    with old.open() as f:
        ref = {tuple(r[k] for k in fields):r for r in csv.DictReader(f) if r["model"]=="same_rank_weight_spectral"}
    same = {k:0 for k in numbers}
    for r in rows:
        check = ref[tuple(str(r[k]) if r[k] is not None else "" for k in fields)]
        for key in numbers:
            same[key] += int((str(r[key]) if r[key] is not None else "")==check[key])
    return {"archived_raw_sha256":sha256(old),"positions":len(rows),"number_of_matching_values_including_terminal_absences":same}


@torch.inference_mode()
def run(plan,panels,frozen):
    anchor = experiment.ENDPOINT.qualified.native(DEVICE)
    source = experiment.parts(anchor)
    fixed = {tuple(int(j)-1 for j in key.split(":")):v for key,v in frozen["groups"].items()}
    original,rotated16,rotated32,narrow_ranks,narrow,checks = factors(source,fixed)
    verification = REPORT/"head_alignment_audit.json"
    save(verification,{"protocol_sha256":sha256(REPORT/"plan.json"),"groups":checks,
         "all_old_archived_rank_factors_same_bits":all(r["old_truncated_prefix_exact"] for r in checks),
         "first_attention_source_identical":True})
    print("Verified 54 shared groups and their 324 separate query-head affine maps",flush=True)
    final = {}
    for panel,sequences in panels.items():
        ref = READOUT.run_reference(anchor,sequences,DEVICE)
        model = experiment.ENDPOINT.qualified.native(DEVICE)
        native = {}
        for name,weights,ranks in (("unchanged_all128_compact_interface",original,plan["new_ranks"]),
                                   ("spectral_all128_native_bf16",rotated16,plan["new_ranks"]),
                                   ("spectral_old_96_native_bf16",narrow,narrow_ranks)):
            set_native(model,weights,ranks)
            n = sum(t.numel() for t in model.parameters())
            expected = experiment.read(experiment.ANCHOR.REPORT/"construction.json")["parameters"] - (experiment.DELTA if weights is narrow else 0)
            if n!=expected:
                raise ValueError("Width-only counterfactual parameter check failed")
            native[name] = READOUT.measure(model,name,DEVICE,sequences,ref)
            print(panel,name,"complete",flush=True)
        set_fp32(model,original)
        with precision_dispatch():
            # This paired reference isolates enabling the FP32 path from rotating weights.
            native["original_fp32_lane_vs_native"] = READOUT.measure(model,"original_fp32_lane_vs_native",DEVICE,sequences,ref)
            ref_fp32 = READOUT.run_reference(model,sequences,DEVICE)
            fp32 = {}
            for name,weights in (("spectral_all128_f32_factors_f32_VO_and_sdpa",rotated32),
                                 ("spectral_all128_bf16_factors_promoted_to_f32_VO_and_sdpa",rotated16)):
                set_fp32(model,weights)
                fp32[name] = READOUT.measure(model,name,DEVICE,sequences,ref_fp32)
                print(panel,name,"complete",flush=True)
            del ref_fp32
        del ref,model
        gc.collect()
        raw = REPORT/f"{panel}_per_position.csv"
        experiment.DEPTH.prior.csv_save(raw,[r for a in (native,fp32) for b in a.values() for r in b])
        final[panel] = {"native_vs_original_native_bf16":describe(sequences,native),
                        "fp32_vs_unrotated_fp32_lane":describe(sequences,fp32),"per_position_sha256":sha256(raw),
                        "archived_spectral_prefix_replay":compare_replay(panel,native["spectral_old_96_native_bf16"])}
    save(REPORT/"summary.json",{"protocol_sha256":sha256(REPORT/"plan.json"),"head_alignment_sha256":sha256(verification),
                               "old_diagnostic_panels":final})
    for panel,a in final.items():
        print(panel,{k:v["equal_domain_macro_nll_delta"] for branch in (a["native_vs_original_native_bf16"],
                                                                        a["fp32_vs_unrotated_fp32_lane"]) for k,v in branch.items()},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run"))
    action = p.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    rule,panels,previous = freeze()
    if action=="run":
        with Path("/tmp/dry_disutil_20261218/cuda1.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(1)
            run(rule,panels,previous)
