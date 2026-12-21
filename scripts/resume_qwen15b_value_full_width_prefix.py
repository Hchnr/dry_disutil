"""Replay the fixed full-width audit using the exact earlier BF16 prefix."""

import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

import audit_qwen15b_value_full_width_counterfactual as audit
from drydistill.eval_data import sha256
from drydistill.eval_run import save


@torch.inference_mode()
def exact_prefix(source, fixed):
    old_rank, old_arms = audit.experiment.values_weights(source,fixed)
    known = old_arms["same_rank_weight_spectral"]
    plain, transformed16, transformed32, rows = [],[],[],[]
    rng = torch.Generator(device=audit.DEVICE).manual_seed(621759)
    x = torch.randn((9,audit.WIDTH),device=audit.DEVICE,dtype=torch.float64,generator=rng)
    for i,(v,b,o,gain) in enumerate(source):
        base = audit.compose(list(v),list(b),list(o))
        plain.append(base)
        if not i:
            transformed16.append(base)
            transformed32.append(tuple(t.float() for t in base))
            continue
        nv,nb,no = known[i]
        unfolded, rounded = ([],[],[]),([],[],[])
        offset = 0
        for g,r in enumerate(old_rank[i]):
            w,z,y = v[g].double(),b[g].double(),o[g].reshape(audit.HEADS*audit.WIDTH,audit.DIM).double()
            project,recover,_ = audit.experiment.spectral.basis(w,z,y,gain.double())
            w1,z1,y1 = project@w,project@z,y@recover
            energy = (w1.square().sum(1)+z1.square()).clamp_min(1e-30).sqrt()
            scale = (y1.norm(dim=0).clamp_min(1e-20)/energy).sqrt()
            exact = (w1*scale[:,None],z1*scale,(y1/scale).reshape(audit.HEADS,audit.WIDTH,audit.DIM))
            geometry = audit.independent_algebra(w,z,y.reshape(audit.HEADS,audit.WIDTH,audit.DIM),*exact,gain.double(),x)
            old = (nv[offset:offset+r],nb[offset:offset+r],
                   no[:,offset*audit.HEADS:(offset+r)*audit.HEADS].reshape(audit.WIDTH,audit.HEADS,r).transpose(0,1))
            full = [t.bfloat16() for t in exact]
            computed = (full[0][:r],full[1][:r],full[2][:,:,:r])
            delta = {}
            for name,a,b_ in zip(("V_weight","V_bias","O_weight"),computed,old,strict=True):
                d = (a.float()-b_.float()).abs()
                delta[name] = {"different_BF16_bits":int((a.contiguous().view(torch.int16)!=b_.contiguous().view(torch.int16)).sum()),
                               "max_absolute_difference":float(d.max()),"total_elements":a.numel()}
            if max(geometry)>1e-8 or max(r["max_absolute_difference"] for r in delta.values())>1e-6:
                raise ValueError(f"Unexpected non-roundoff prefix or head mismatch layer {i+1} group {g+1}: {geometry}, {delta}")
            computed[0].copy_(old[0])
            computed[1].copy_(old[1])
            computed[2].copy_(old[2])
            rows.append({"layer":i+1,"KV_group":g+1,"query_heads":[g*audit.HEADS+h+1 for h in range(audit.HEADS)],
                         "archived_rank":r,"old_truncated_prefix_exact":all(torch.equal(a,b_) for a,b_ in zip(computed,old,strict=True)),
                         "before_prefix_alignment":delta,"fp64_max_per_head_relative_rms_operator_residual":geometry[0],
                         "fp64_max_bias_difference":geometry[1],"fp64_max_explicit_causal_head_difference":geometry[2]})
            for to,source_ in zip(unfolded,exact,strict=True):
                to.append(source_.float())
            for to,source_ in zip(rounded,full,strict=True):
                to.append(source_)
            offset += r
        transformed16.append(audit.compose(*rounded))
        transformed32.append(audit.compose(*unfolded))
    return plain,transformed16,transformed32,old_rank,known,rows


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    plan,panels,frozen = audit.freeze()
    save(audit.REPORT/"prefix_alignment_receipt.json",{"protocol_sha256":sha256(audit.REPORT/"plan.json"),
         "wrapper_source_sha256":sha256(Path(__file__)),"scope":"The first invocation stopped at tiny independent full-vs-narrow "
         "FP64-to-BF16 prefix differences before any document forward. Keep every original narrow BF16 retained element "
         "literally unchanged, only append the forgotten axes of the same full-rank transform. Verify each original prefix, "
         "shape and explicit FP64 per-head affine identity. Alignment applies to the native BF16 and BF16-promoted controls. "
         "The full unrounded FP32 shadow and the old 96-axis arm remain as specified."})
    with Path("/tmp/dry_disutil_20261218/cuda1.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(1)
        with patch.object(audit,"factors",exact_prefix):
            audit.run(plan,panels,frozen)
