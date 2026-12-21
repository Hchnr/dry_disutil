"""Audit analytic relative-distance envelopes of saved native BF16 Q/K gains."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.olmo_rope import olmo_sliding_rotary_config
from scripts.ifeval_run import sha, verify, write_json

BASE = Path("reports/delta_geometry")
SOURCE = BASE / "olmo31_reciprocal_rope_gains"
NULL = BASE / "olmo31_reciprocal_rope_commuting_null"
PORT = BASE / "tf_opd_code31_reference/formal_reference"
OUT = BASE / "olmo31_rope_radius_bound" / "audit.json"
RADII = (0, 8, 32, 128, 512, 1024, 2048, 4096, 8192)
POINTS = (*RADII, 65536, 131072, 262144)


def read(path):
    return json.loads(path.read_text())


def specification():
    folders = {
        "original_protocol": SOURCE/"protocol.json",
        "original_construction": SOURCE/"construction.json",
        "null_protocol": NULL/"protocol.json",
        "null_construction": NULL/"construction.json",
        "ported_parent": PORT/"checkpoint.json",
        "ported_child": PORT/"reciprocal_transfer/checkpoint.json",
    }
    known = (
        "d08b18e72b07edc8659870db90330c0ca7b1c871a4a2322915f37a9d360285fe",
        "84ea3b61934bd34e7322b671f67a12a18bccee82d0fa57ea421cab4863ae7670",
        "7461c6ae1e93ed4d41232e9407f5bd6167174cda436dfea00ec9b2d825d94a15",
        "2f7269b9958467d7099c18e01ff103dc3c47cb52f684d943cfc4592957ef4002",
        "020ac69d09ecf710c777d68f9e1ce27f8740ff6bdfb231e666bf1f5a9a1eeab0",
        "b449d1ef6003cb5c39c7152eca84c2343cd56edc150e6b2bf8452ee6368aac42",
    )
    for p,d in zip(folders.values(),known,strict=True):
        verify(p,d)
    data = {k:read(p) for k,p in folders.items()}
    a,b,c,d = (data[k] for k in ("original_protocol","original_construction","null_protocol","null_construction"))
    pp,pc = data["ported_parent"],data["ported_child"]
    if pp["weights_sha256"]!=pc["parent_sha256"] or pp["config_sha256"]!=pc["config_sha256"]:
        raise ValueError("TF-OPD child does not point to its independently packed parent")
    if a["parent_weights_sha256"]!=b["parent_weights_sha256"] or c["parent_weights_sha256"]!=a["parent_weights_sha256"]:
        raise ValueError("Original reciprocal and null do not share their recorded donor")
    if b["protocol_sha256"]!=known[0] or d["protocol_sha256"]!=known[2]:
        raise ValueError("Construction receipts point at different protocols")
    parent=Path(a["parent"])
    recip=b["physically_changed_weights"]["reciprocal"]
    null=d["weights"]
    for bundle in (recip,null):
        verify(Path(bundle["path"]),bundle["sha256"])
    for item,path in ((pp,Path(pp["path"])),(pc,Path(pc["path"]))):
        verify(path/"config.json",item["config_sha256"])
    verify(parent/"config.json",a["sources"][str(parent/"config.json")])
    groups={
        "original_reciprocal": (parent,parent/"model.safetensors",Path(recip["path"]),
                                a["parent_weights_sha256"],recip["sha256"]),
        "commuting_null": (parent,parent/"model.safetensors",Path(null["path"]),
                          a["parent_weights_sha256"],null["sha256"]),
        "tf_opd_port": (Path(pp["path"]),Path(pp["path"])/"model.safetensors",
                       Path(pc["path"])/"model.safetensors",pp["weights_sha256"],pc["weights_sha256"]),
    }
    return groups,{str(p):h for p,h in zip(folders.values(),known,strict=True)}


def keys(i):
    return [f"model.layers.{i}.self_attn.{side}_norm.weight" for side in ("q","k")]


def load_gains(path,layer_count):
    layers={}
    with safe_open(path,framework="pt",device="cpu") as file:
        for i in range(layer_count):
            words=[file.get_tensor(k) for k in keys(i)]
            if any(w.dtype!=torch.bfloat16 or w.shape!=(4096,) for w in words):
                raise ValueError("Expected actual BF16 32-head Q/K RMS gains")
            layers[i]=torch.stack(words).reshape(2,32,2,64)
    checksum=sha256()
    for i in range(layer_count):
        checksum.update(layers[i].contiguous().view(torch.uint8).numpy())
    return layers,checksum.hexdigest()


def terms(gains):
    q,k=gains.numpy()
    # The upper-right entry is negative under the standard rotation convention.
    return np.stack((q[:,0]*k[:,0],q[:,1]*k[:,1],-q[:,0]*k[:,1],q[:,1]*k[:,0]))


def grouped_energy(coeff):
    squares=np.square(coeff)
    return squares[:2].sum(axis=(0,1)),squares[2:].sum(axis=(0,1))


def direct_blocks(gains,angles):
    cos,sin=np.cos(angles),np.sin(angles)
    rotation=np.stack((cos,-sin,sin,cos),axis=-1).reshape(64,2,2)
    q,k=np.swapaxes(gains.numpy(),2,3)
    return q[...,None]*rotation*k[...,None,:]


def calculate(base,new,omega,scale,radii,points):
    old,new=base.to(torch.float64),new.to(torch.float64)
    coeff0,coeff1=terms(old),terms(new)
    n0,n1=grouped_energy(coeff1-coeff0)
    d0,d1=grouped_energy(coeff0)
    u,v=n1-n0,d1-d0
    nbase,dbase=float(n0.sum()),float(d0.sum())
    r0=nbase/dbase
    # Both sums are weighted by the same sin-squared at a fixed distance.
    def exact(distance):
        angles=np.asarray(distance)[...,None]*omega
        sq=np.sin(angles)**2
        return np.sqrt((nbase + sq@u)/(dbase + sq@v))

    scan=exact(np.arange(max(radii)+1,dtype=np.float64))
    witness=np.maximum.accumulate(scan)
    numeric=[]
    direct_error=0.
    for d in points:
        angles=d*omega
        ref,cand=direct_blocks(old,angles),direct_blocks(new,angles)
        direct=float(np.linalg.norm(cand-ref)/np.linalg.norm(ref))
        proxy=float(exact(d))
        direct_error=max(direct_error,abs(direct-proxy))
        numeric.append(direct)
    if direct_error>2e-14:
        raise ValueError("Analytic coefficient formula disagrees with direct 2x2 rotations")

    bounds=[]
    for radius in (*radii,None):
        m=np.sin(np.minimum(omega*radius,np.pi/2))**2 if radius is not None else np.ones_like(omega)
        floor=dbase+m@np.minimum(v,0)
        if floor<=0:
            raise ValueError("Relative normalization floor must be strictly positive")
        naive_upper=np.sqrt((nbase+m@np.maximum(u,0))/floor)
        anchored_upper=np.sqrt(r0+(m@np.maximum(u-r0*v,0))/floor)
        upper=min(naive_upper,anchored_upper)
        attainable=float(witness[radius if radius is not None else -1])
        if attainable>upper+2e-14 or (radius is None and max(numeric)>upper+2e-14):
            raise ValueError("Observed distance lies outside its interval bound")
        sample_slice=scan[:radius+1] if radius is not None else scan
        bounds.append({
            "radius":radius,"observed_integer_max":attainable,"witness_integer":int(sample_slice.argmax()),
            "bound":float(upper),"anchored_bound":float(anchored_upper),"plain_bound":float(naive_upper),
            "denominator_sq_lower_relative_to_zero":float(floor/dbase),
            "absolute_scaled_operator_bound":float(scale**2*np.sqrt(nbase+m@np.maximum(u,0))/np.sqrt(128)),
        })
    active=np.any((coeff1!=coeff0).reshape(4,32,64),axis=(0,1))
    changed=omega[active]
    return {
        "exact_at_distances":numeric,"bounds":bounds,"max_direct_formula_abs_error":direct_error,
        "actual_changed_gain_entries":int((new!=old).sum()),
        "gain_squared_displacement":float((new-old).square().sum()),
        "offdiagonal_change_sq_over_diagonal_change_sq":float(n1.sum()/max(nbase,1e-300)),
        "active_frequency_min":float(changed.min()),"active_frequency_max":float(changed.max()),
        "earliest_possible_sine_ceiling_saturation":float(np.pi/(2*changed.max())),
        "last_possible_sine_ceiling_saturation":float(np.pi/(2*changed.min())),
    }


def tensor_match(a,b):
    return sum(a[i].view(torch.int16).eq(b[i].view(torch.int16)).all(dim=(1,2,3)).sum().item() for i in a)

def port_compare(original,ported,results):
    a0,a1=original
    b0,b1=ported
    active_a={i:a0[i].view(torch.int16)!=a1[i].view(torch.int16) for i in a0}
    active_b={i:b0[i].view(torch.int16)!=b1[i].view(torch.int16) for i in b0}
    active_n=sum(x.sum().item() for x in active_a.values())
    active_same={k:sum(((x[i].view(torch.int16)==y[i].view(torch.int16))
                       &active_a[i]).sum().item() for i in x)
                 for k,x,y in (("parents",a0,b0),("reciprocal_children",a1,b1))}
    aligned=zip(results["original_reciprocal"]["stages"],results["tf_opd_port"]["stages"],strict=True)
    max_exact,max_bound=0.,0.
    for x,y in aligned:
        max_exact=max(max_exact,max(abs(a-b) for a,b in zip(x["exact_at_distances"],y["exact_at_distances"],strict=True)))
        max_bound=max(max_bound,max(abs(a["bound"]-b["bound"]) for a,b in zip(x["bounds"],y["bounds"],strict=True)))
    return {
        "bitwise_gain_tensors_out_of_64":{"parents":tensor_match(a0,b0),"reciprocal_children":tensor_match(a1,b1)},
        "touched_gain_coordinate_count":active_n,
        "support_bits_differ":sum((active_a[i]!=active_b[i]).sum().item() for i in active_a),
        "bitwise_touched_gain_values":active_same,
        "max_relative_point_error_difference_at_logged_distances":max_exact,
        "max_relative_radius_bound_difference":max_bound,
    }


def run(out):
    groups, receipts=specification()
    artifacts,results={},{}
    for role,(folder,base_file,new_file,base_receipt,new_receipt) in groups.items():
        cfg=AutoConfig.from_pretrained(folder,local_files_only=True)
        base,base_gains=load_gains(base_file,cfg.num_hidden_layers)
        new,new_gains=load_gains(new_file,cfg.num_hidden_layers)
        artifacts[role]=(base,new)
        local=olmo_sliding_rotary_config(cfg)
        global_rot=Olmo3RotaryEmbedding(cfg,device="cpu")
        local_rot=Olmo3RotaryEmbedding(local,device="cpu") if local is not None else global_rot
        configs={"full_attention":global_rot,"sliding_attention":local_rot}
        stages=[]
        for i,which in enumerate(cfg.layer_types):
            rot=configs[which]
            omega=rot.inv_freq.detach().double().numpy()
            scale=float(rot.attention_scaling)
            a=calculate(base[i],new[i],omega,scale,RADII,POINTS)
            stages.append({"layer":i+1,"native_attention_type":which,"rotary_scale":scale,**a})
        summaries=[]
        for i,radius in enumerate((*RADII,None)):
            b=[x["bounds"][i] for x in stages]
            summarize=lambda key:{"median":median(v[key] for v in b),"max":max(v[key] for v in b)}
            summaries.append({"radius":radius,**{k:summarize(k) for k in (
                "bound","observed_integer_max","absolute_scaled_operator_bound","denominator_sq_lower_relative_to_zero")}})
        block={
            "parent":str(base_file),"candidate":str(new_file),"parent_file_receipt_sha256":base_receipt,
            "candidate_file_receipt_sha256":new_receipt,"parent_loaded_gain_bytes_sha256":base_gains,
            "candidate_loaded_gain_bytes_sha256":new_gains,"config_sha256":sha(folder/"config.json"),
            "frequencies":{k:{"inv_freq_float32_bytes_sha256":sha256(o.inv_freq.detach().cpu().numpy()).hexdigest(),
                              "attention_scale":float(o.attention_scaling)}
                           for k,o in configs.items()},
            "summary":summaries,
            "exact_at_distances":{"median":[median(x["exact_at_distances"][i] for x in stages) for i in range(len(POINTS))],
                                  "max":[max(x["exact_at_distances"][i] for x in stages) for i in range(len(POINTS))]},
            "max_direct_formula_abs_error":max(s["max_direct_formula_abs_error"] for s in stages),
            "changed_gain_count":sum(s["actual_changed_gain_entries"] for s in stages),
            "actual_gain_squared_displacement":sum(s["gain_squared_displacement"] for s in stages),
            "stages":stages,
        }
        results[role]=block
        print(role,"gain bytes",base_gains[:12],new_gains[:12],"max error",block["max_direct_formula_abs_error"],
              flush=True)
    old,ported=artifacts["original_reciprocal"],artifacts["tf_opd_port"]
    comparison=port_compare(old,ported,results)
    out.parent.mkdir(parents=True,exist_ok=True)
    write_json(out,{
        "source_sha256":sha(Path(__file__)), "receipt_sha256":receipts, "radii":list(RADII),
        "point_distances":list(POINTS),"full_integer_distance_count_per_layer":max(RADII)+1,
        "float_assumption":"Frozen BF16 gains and native inverse frequencies represent exact constants; "
                           "calculate ideal RoPE operator with stable FP64 arithmetic. Does not include "
                           "actual BF16 trigonometry or runtime rounding.",
        "ported_vs_original":comparison,
        "groups":results,
    })
    print("TF-OPD vs original gains and envelope",comparison,"saved",out,flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    run(args.out)
