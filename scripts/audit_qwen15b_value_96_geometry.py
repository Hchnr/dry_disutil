"""Audit weighted V/O operators for the fixed matched 96-axis negative result."""

import fcntl
from pathlib import Path

import numpy as np
import torch

import score_qwen15b_value_coordinate_96 as experiment
from drydistill.eval_data import sha256
from drydistill.eval_run import save


@torch.inference_mode()
def audit():
    root = experiment.REPORT
    fitted = experiment.read(root / "fit_schedule.json")
    scored = experiment.read(root / "static_rank_transfer.json")
    if scored["fit_schedule_sha256"] != sha256(root/"fit_schedule.json"):
        raise ValueError("The matched ratio labels must refer to the genuine fixed masks")
    model = experiment.ENDPOINT.qualified.native(experiment.DEVICE)
    source = experiment.parts(model)
    facts = {tuple(int(j)-1 for j in key.split(":")):v for key,v in fitted["groups"].items()}
    ranks,arms = experiment.values_weights(source,facts)
    result = []
    for i,(v,b,o,gain) in enumerate(source):
        offset = 0
        for g,r in enumerate(ranks[i]):
            if r==experiment.DIM:
                offset += r
                continue
            row = {"layer":i+1,"kv_group":g+1,"rank":r}
            before_v,before_b,before_o = v[g].double(),b[g].double(),o[g].reshape(experiment.HEADS*experiment.WIDTH,experiment.DIM).double()
            for role,layers in arms.items():
                q,w,e = layers[i]
                a = q[offset:offset+r]
                z = w[offset:offset+r]
                u = e[:,offset*experiment.HEADS:(offset+r)*experiment.HEADS].reshape(experiment.WIDTH,experiment.HEADS,r)
                y = u.permute(1,0,2).reshape(experiment.HEADS*experiment.WIDTH,r)
                value,bias = experiment.spectral.errors(before_v,before_b,before_o,a,z,y,gain.double())
                row[role] = {"relative_input_RMS_weighted_VO_Frobenius":value,"relative_affine_bias_error":bias}
            pro,inv,e = experiment.spectral.basis(before_v,before_b,before_o,gain.double())
            a,z,y = pro@before_v,pro@before_b,before_o@inv
            energy = (a.square().sum(1)+z.square()).clamp_min(1e-30).sqrt()
            scale = (y.norm(dim=0).clamp_min(1e-20)/energy).sqrt()
            full_value,bias = experiment.spectral.errors(before_v,before_b,before_o,(a*scale[:,None]).bfloat16(),
                                    (z*scale).bfloat16(),(y/scale).bfloat16(),gain.double())
            row["all_128_spectral_axes_rotated_static"] = {"relative_input_RMS_weighted_VO_Frobenius":full_value,
                                                          "relative_affine_bias_error":bias}
            row["spectral_discarded_metric_energy_fraction"] = float(e[r:].sum()/e.sum())
            result.append(row)
            offset += r
    summary = {}
    for k in ("same_mask_direct","same_rank_weight_spectral","causal_context_fold","all_128_spectral_axes_rotated_static"):
        summary[k] = {v:{"median":float(np.median([r[k][v] for r in result])),
                         "maximum":max(r[k][v] for r in result)} for v in result[0][k]}
    summary["median_regularized_spectral_removed_energy_fraction"] = float(np.median([r["spectral_discarded_metric_energy_fraction"] for r in result]))
    save(root/"same_width_weight_geometry.json",{"fit_schedule_sha256":sha256(root/"fit_schedule.json"),
         "scope":"No model forwards or new holdout reads. Whole GQA value/output weight products stacked over all six heads; "
                 "full-width rotated comparator is static roundoff only and was not scored in language modeling.",
         "groups":result,"summary":summary})
    print(summary,flush=True)


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    with Path("/tmp/dry_disutil_20261218/cuda1.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(1)
        audit()
