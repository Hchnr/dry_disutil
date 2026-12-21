"""Replay the single sealed FFN mask at fixed finite doses on its training windows."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

import olmo32b_ffn_global_token_adjoint as candidate


base,shared,anchors,matched=candidate.base,candidate.shared,candidate.anchors,candidate.matched
REPORT=candidate.REPORT/"finite_dose"
LOCK=REPORT/"protocol.json"
DOSES=(0.03125,0.125,0.25,0.5,1.0)


def freeze():
    path=candidate.REPORT/"protocol.json"
    candidate_receipt=candidate.REPORT/"construction.json"
    plan=base.read(path)
    rec=base.read(candidate_receipt)
    if rec["protocol_sha256"]!=shared.sha256(path) or rec["manifest_sha256"]!=shared.sha256(
            candidate.OUT/candidate.ROLE/candidate.first.accepted.MANIFEST):
        raise ValueError("The sealed physical shortlist changed")
    sources=(Path(__file__),Path(candidate.__file__),path,candidate_receipt,
             candidate.REPORT/"frozen_adjoint_selection.json",candidate.REPORT/"outcome.json")
    rows={"source_sha256":{str(x):shared.sha256(x) for x in sources},"selected":candidate.ROLE,
          "fixed_doses":DOSES,"scope":"No new selection. For the same physically written axes, add a scaled "
          "output correction at the parent FFN shape, then compare the exact native physical width. "
          "Fit and CHECK are the original frozen training cuts. No development or independent evaluation data."}
    REPORT.mkdir(parents=True,exist_ok=True)
    if LOCK.exists() and base.read(LOCK)!=rows:
        raise ValueError("The fixed finite dose audit changed")
    shared.save(LOCK,rows)
    return plan,rec


def resources(model,selection):
    state={}
    with ExitStack() as files:
        dense=matched.DenseRows(files)
        for i,opts in selection.items():
            layer=model.model.layers[int(i)]
            original=dense.layer(int(i))
            kept,_=matched.native_coordinates(layer.mlp,original)
            d=layer.mlp.down_proj.weight.device
            removed=torch.searchsorted(kept,torch.tensor(opts["removed"])).to(d)
            restored=torch.tensor(opts["restored"],dtype=torch.long)
            state[int(i)]={"cut":removed,"removed_weight":layer.mlp.down_proj.weight[:,removed].detach().float(),
                           "restored_weight":original[2][:,restored].contiguous().to(d,torch.float32),
                           "restore_gate":original[0][restored].contiguous().to(d),
                           "restore_up":original[1][restored].contiguous().to(d)}
    return state


@contextmanager
def apply(model,prepared,dose):
    saved={}
    with ExitStack() as stack:
        for i,state in prepared.items():
            mlp=model.model.layers[i].mlp
            def before(_module,args,i=i):
                saved[i]=args[0]

            def output(_module,args,value,i=i,state=state,mlp=mlp):
                x=saved.pop(i)
                delta=-(args[0][...,state["cut"]].float() @ state["removed_weight"].T)
                if len(state["restore_gate"]):
                    replacement=mlp.act_fn(F.linear(x,state["restore_gate"]))*F.linear(x,state["restore_up"])
                    delta=delta+replacement.float() @ state["restored_weight"].T
                return (value.float()+dose*delta).to(value.dtype)

            stack.callback(mlp.register_forward_pre_hook(before).remove)
            stack.callback(mlp.down_proj.register_forward_hook(output).remove)
        yield
    if saved:
        raise ValueError("A fixed site did not complete the counterfactual branch")


@torch.inference_mode()
def run(plan,receipt,devices):
    model=anchors.load(candidate.PARENT,devices)
    changes=resources(model,receipt["layer_allocation"])
    results={}
    for group in ("fit","check"):
        docs=plan[group]
        with shared.olmo_layer_rope(model):
            baseline=candidate.native_losses(model,docs)
            steps={}
            for d in DOSES:
                with apply(model,changes,d):
                    scores=candidate.native_losses(model,docs)
                steps[str(d)]=[b-a for a,b in zip(baseline,scores,strict=True)]
                print(group,"parent-shaped dose",d,steps[str(d)],flush=True)
            with patch.object(matched,"OUT",candidate.OUT):
                with matched.physical_variant(model,candidate.ROLE,receipt,plan):
                    actual=candidate.native_losses(model,docs)
        results[group]={"baseline_nll":baseline,"parent_shape_delta_nll":steps,
                        "physical_delta_nll":[b-a for a,b in zip(baseline,actual,strict=True)],
                        "documents":[{"domain":r["domain"],"document":r["document"]} for r in docs]}
    shared.save(REPORT/"result.json",{"protocol_sha256":shared.sha256(LOCK),"groups":results})
    print("Finite dose audit complete",results,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with ExitStack() as locks:
        for i in (5,6):
            lease=locks.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices=[torch.device("cuda:5"),torch.device("cuda:6")]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        p,r=freeze()
        run(p,r,devices)
