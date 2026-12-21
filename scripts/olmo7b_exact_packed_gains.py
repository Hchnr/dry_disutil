"""Pack parent Q/K gains without response aliases and verify cold native identity."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

import olmo7b_alias_reallocate as reallocate

REPORT = reallocate.REPORT.with_name("exact_packed_gains")
OUT = reallocate.OUT.parent.with_name(REPORT.name) / "rank384_exact_packed_gains"
old = reallocate.old
read, digest, save = reallocate.read, reallocate.digest, reallocate.save


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    file = REPORT/"protocol.json"
    prior = reallocate.REPORT/"protocol.json"
    sources = (Path(__file__),Path(reallocate.__file__),prior,reallocate.alg.RECEIPT)
    upstream = read(prior)
    plan = {"pins":{str(p):digest(p) for p in sources},"fit":upstream["fit"],
            "parameters":upstream["parameters"],"parent_files":upstream["parent_files"],
            "design":"Pack all and only zero Q/K gains of the previously certified parent. There is no "
                     "alias, fit, or selected parameter. Compare cold native full logits and KV with the "
                     "parent on already-open FIT texts and match normal batch-one and batch-two decode. "
                     "Keep the pending alias experiment's independent set sealed."}
    if file.exists() and read(file)!=plan:
        raise ValueError("Frozen packing identity inputs changed")
    if not file.exists():
        save(file,plan)
    return plan


def bit_equal(actual, expected):
    if actual.dtype!=torch.bfloat16 or not torch.equal(actual.view(torch.int16),expected.view(torch.int16)):
        raise ValueError("The packed checkpoint changed an original native BF16 value")
    return actual.numel()


@torch.inference_mode()
def verify(plan,audit,device):
    parent = old.load_paired_parent_vocab(old.PARENT,device)
    packed = reallocate.load_packed(OUT,device)
    physical = sum(w.numel() for w in packed.parameters())
    if physical!=audit["physical_parameters"]:
        raise ValueError("Packing count is inconsistent after cold load")
    docs=[]
    with old.olmo_layer_rope(parent),old.olmo_layer_rope(packed):
        for row in plan["fit"]:
            ids=torch.tensor([row["ids"]],device=device)
            a=parent(input_ids=ids,use_cache=False).logits
            b=packed(input_ids=ids,use_cache=False).logits
            docs.append({"id":row["id"],"domain":row["domain"],"equal_logits":bit_equal(a,b)})
        decode=[]
        for batch in (1,2):
            ids=torch.tensor([row["ids"][:129] for row in plan["fit"][:batch]],device=device)
            a=parent(input_ids=ids,use_cache=True)
            b=packed(input_ids=ids,use_cache=True)
            count=bit_equal(a.logits,b.logits)
            for _ in range(4):
                step=a.logits[:,-1].argmax(-1,keepdim=True)
                a=parent(input_ids=step,past_key_values=a.past_key_values,use_cache=True)
                b=packed(input_ids=step,past_key_values=b.past_key_values,use_cache=True)
                count+=bit_equal(a.logits,b.logits)
            kv=0
            for left,right in zip(a.past_key_values.layers,b.past_key_values.layers,strict=True):
                kv+=bit_equal(left.keys,right.keys)+bit_equal(left.values,right.values)
            decode.append({"batch":batch,"decode_steps":4,"equal_logits":count,"equal_kv":kv})
    result={"parent_parameters":plan["parameters"],"physical_parameters":physical,
            "total_fit_logits_bitwise_same":sum(x["equal_logits"] for x in docs),
            "fit_documents":docs,"native_cache":decode,"checkpoint_sha256":audit["model_sha256"],
            "independent_train":"sealed","original_quality":"parent-certified; this control tests native identity"}
    save(REPORT/"native_exact_witness.json",result)
    print("Exact packing cold native witness",result["total_fit_logits_bitwise_same"],decode,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",type=int,choices=(4,5),default=4)
    args=p.parse_args()
    plan=freeze()
    if (REPORT/"native_exact_witness.json").exists():
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    with (old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        saved=REPORT/"physical_audit.json"
        with patch.multiple(reallocate,OUT=OUT,REPORT=REPORT):
            audit=read(saved) if saved.exists() else reallocate.export(plan,[])
        verify(plan,audit,device)


if __name__=="__main__":
    main()
