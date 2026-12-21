"""Archive exact RMS gains and diagonal rows without changing the original execution format."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from drydistill.eval_run import save
from olmo32b_exact_gain_codebooks import addresses, codebook
from olmo7b_value_head_response import digest, read

ROOT=Path("reports/query_compact/olmo3_vocab_paired_parent")
REPORT=ROOT/"exact_rms_row_codebooks"
PARENT_REPORT=ROOT/"exact_packed_gains"
TENSOR="model.safetensors"
MAP="exact_rms_row_codebooks.json"
BITS="exact_rms_row_refs.bits"


def freeze():
    REPORT.mkdir(parents=True,exist_ok=True)
    parent=read(PARENT_REPORT/"physical_audit.json")
    parent_path=Path(parent["checkpoint"])
    output=parent_path.parent.with_name(REPORT.name)/"rank384_rms_row_codebook_archive"
    locks=(Path(__file__),Path("scripts/olmo32b_exact_gain_codebooks.py"),PARENT_REPORT/"physical_audit.json")
    protocol=REPORT/"protocol.json"
    payload={"pins":{str(x):digest(x) for x in locks},"source":str(parent_path),
             "checkpoint":str(output),"source_model_sha256":parent["model_sha256"],
             "source_parameters":parent["physical_parameters"],
             "design":"Archive only exact BF16 bit patterns of one-dimensional RMS gains and each compact "
                      "Q/K projection's last diagonal RMS carrier row. Count all local index maps and "
                      "descriptors. Restore every BF16 value, tensor shape and original algorithm before "
                      "ordinary model loading. There is no RMS rank, architecture, active weight or runtime "
                      "buffer change. No text, model forward, candidate search or original quality rescore."}
    if protocol.exists():
        if read(protocol)!=payload:
            raise ValueError("Frozen exact RMS archive source changed")
    else:
        save(protocol,payload)
    return payload


def add_table(entries,bits,state,key,values,vector_name,role):
    table,index,width=codebook(values)
    if (values.numel()-table.numel())*2 <= len(index)+16:
        return False
    state[vector_name]=table
    entries.append({"tensor":key,"table":vector_name,"role":role,"original_values":values.numel(),
                    "codebook_values":table.numel(),"offset":len(bits),"bytes":len(index),"bits_per_index":width})
    bits.extend(index)
    return True


def archive(plan):
    source,output=map(Path,(plan["source"],plan["checkpoint"]))
    if digest(source/TENSOR)!=plan["source_model_sha256"]:
        raise ValueError("Source physical model checksum changed")
    output.parent.mkdir(parents=True,exist_ok=True)
    draft=output.with_name(output.name+".partial")
    draft.mkdir()
    original=load_file(source/TENSOR)
    state=dict(original)
    entries,bits=[],bytearray()
    for name,value in sorted(original.items()):
        if value.dtype!=torch.bfloat16:
            continue
        if value.ndim==1 and name.endswith("norm.weight"):
            role="active_qk_gain" if ".self_attn." in name else "residual_norm"
            add_table(entries,bits,state,name,value,name,role)
        elif name.endswith((".self_attn.q_proj.weight",".self_attn.k_proj.weight")):
            extra=f"rms_diagonal_codebook.{name}"
            if extra in original:
                raise ValueError(f"Auxiliary archive key collision: {extra}")
            if add_table(entries,bits,state,name,value[-1],extra,"diagonal_carrier"):
                state[name]=value[:-1]
    if not entries:
        raise ValueError("No exact archive gain was found")
    save_file(state,draft/TENSOR,metadata={"format":"pt"})
    (draft/BITS).write_bytes(bits)
    save(draft/MAP,{"protocol_sha256":digest(REPORT/"protocol.json"),"map":BITS,"entries":entries,
                    "original_logical_parameters":plan["source_parameters"]})
    for f in source.iterdir():
        if f.is_file() and f.name!=TENSOR:
            (draft/f.name).hardlink_to(f)
    draft.rename(output)
    return output


def reconstruct(path):
    path=Path(path)
    descriptor=read(path/MAP)
    state=load_file(path/TENSOR)
    payload=(path/descriptor["map"]).read_bytes()
    for item in descriptor["entries"]:
        n,reference=item["tensor"],item["table"]
        codes=state.pop(reference)
        if codes.dtype!=torch.bfloat16 or len(codes)!=item["codebook_values"]:
            raise ValueError(f"Invalid exact archive dictionary: {n}")
        values=codes[addresses(payload,item)]
        if item["role"]=="diagonal_carrier":
            state[n]=torch.cat((state[n],values[None]))
        else:
            state[n]=values
    return state,descriptor


def verify(plan):
    source,packed=map(Path,(plan["source"],plan["checkpoint"]))
    restored,descriptor=reconstruct(packed)
    if descriptor["protocol_sha256"]!=digest(REPORT/"protocol.json"):
        raise ValueError("Archive layout doesn't match its source protocol")
    cpu_bits={"body_tensors":0,"body_bf16_values":0,"body_other_values":0}
    with safe_open(source/TENSOR,framework="pt",device="cpu") as f:
        if set(f.keys())!=set(restored):
            raise ValueError("Decoded body tensor keys differ from the parent")
        for key in f.keys():
            old,new=f.get_tensor(key),restored[key]
            if old.dtype!=new.dtype or old.shape!=new.shape:
                raise ValueError(f"Decoded shape/dtype differs: {key}")
            left,right=(old.view(torch.int16),new.view(torch.int16)) if old.dtype==torch.bfloat16 else (old,new)
            if not torch.equal(left,right):
                raise ValueError(f"Decoded bit pattern changed: {key}")
            cpu_bits["body_tensors"]+=1
            field="body_bf16_values" if old.dtype==torch.bfloat16 else "body_other_values"
            cpu_bits[field]+=old.numel()
    links={}
    for f in source.iterdir():
        if f.is_file() and f.name!=TENSOR:
            copied=packed/f.name
            if not copied.samefile(f):
                raise ValueError(f"An original sidecar was not inherited exactly: {f.name}")
            links[f.name]=digest(f)
    saved_values=sum(x["original_values"]-x["codebook_values"] for x in descriptor["entries"])
    sizes=lambda folder:sum(x.stat().st_size for x in folder.iterdir() if x.is_file())
    net=sizes(source)-sizes(packed)
    if saved_values<=0 or net<=0:
        raise ValueError("The archive must reduce total physical bytes")
    by_role={}
    for entry in descriptor["entries"]:
        role=entry["role"]
        bucket=by_role.setdefault(role,{"vectors":0,"bf16_values_saved":0,"index_bytes":0})
        bucket["vectors"]+=1
        bucket["bf16_values_saved"]+=entry["original_values"]-entry["codebook_values"]
        bucket["index_bytes"]+=entry["bytes"]
    result={"archive":str(packed),"logical_parameters_after_restore":plan["source_parameters"],
            "serialized_bf16_weight_values_replaced_by_integer_refs":saved_values,
            "net_checkpoint_bytes_saved":net,"parent_package_bytes":sizes(source),"archive_package_bytes":sizes(packed),
            "by_role":by_role,"map_bytes":(packed/BITS).stat().st_size,"descriptor_bytes":(packed/MAP).stat().st_size,
            "complete_restored_body_bit_check":cpu_bits,"original_sidecar_sha256":links,
            "files_sha256":{x.name:digest(x) for x in packed.iterdir() if x.is_file()},
            "scope":"Offline exact representation. Original architecture and restored resident weights are identical."}
    save(REPORT/"physical_audit.json",result)
    print("Exact RMS archive",saved_values,"BF16 slots,",net,"net bytes;",cpu_bits,flush=True)


def restore(plan,output):
    packed=Path(plan["checkpoint"])
    state,_=reconstruct(packed)
    output.mkdir(parents=True,exist_ok=False)
    save_file(state,output/TENSOR,metadata={"format":"pt"})
    for f in Path(plan["source"]).iterdir():
        if f.is_file() and f.name!=TENSOR:
            (output/f.name).hardlink_to(packed/f.name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("archive","verify","restore"))
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    plan=freeze()
    if args.stage=="archive":
        if not Path(plan["checkpoint"]).exists():
            archive(plan)
        verify(plan)
    elif args.stage=="verify":
        verify(plan)
    else:
        if args.output is None:
            cli.error("restore requires --output")
        restore(plan,args.output)
