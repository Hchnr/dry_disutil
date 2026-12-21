"""Qualify the accepted rank-1280 model on the existing B1 and dynamic-row runtimes."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
from time import perf_counter

import audit_olmo32b_spectral_decode as audit
import bench_olmo32b_rank1515_b1_split_graph as b1
import olmo32b_rank1280_tail_guard as accepted
from olmo32b_single_split_decoder import ActiveBatch
import torch


ROLE = "guarded_refit_1280"
CHECKPOINT = accepted.OUT/ROLE
ORIGINAL = b1.pg.REPORT/b1.pg.ROLE/"pg19_b1_and_shrink_split_decoder"
REPORT = accepted.REPORT/ROLE/"runtime_compatibility_b1"


def freeze(output,devices):
    stem=accepted.REPORT/ROLE
    quality=stem/"original_utility/quality_gate_decisions.json"
    complete=accepted.base.read(accepted.REPORT/"outcome.json")
    manifest=accepted.base.read(CHECKPOINT/"vocab_branch.json")
    legacy=accepted.base.read(ORIGINAL/"protocol.json")
    if (complete["selected"]!=ROLE or complete["original_utility"]!="pass" or not complete["independent_pass"] or
            accepted.base.read(quality)[ROLE]["qualification"]!="pass" or
            manifest["physical_parameters"]!=30_805_942_528 or legacy["context"]!=3584 or
            legacy["delivered_steps"]!=audit.resident.STEPS):
        raise ValueError("Expected the accepted rank-1280 model and fixed 3584-token B1 workload")
    old_overlay=accepted.base.read(b1.pg.CHECKPOINT/"overlay.json")
    new_overlay=accepted.base.read(CHECKPOINT/"overlay.json")
    if any(old_overlay[k]!=new_overlay[k] for k in ("projections","ffn_widths")):
        raise ValueError("Fast-path body topology differs from the previously qualified B1 model")
    if (CHECKPOINT/"tokenizer.json").read_bytes()!=(b1.pg.CHECKPOINT/"tokenizer.json").read_bytes():
        raise ValueError("Prompt and output token mapping changed")
    sources=(Path(__file__),Path(b1.__file__),Path("scripts/olmo32b_single_split_decoder.py"),
             Path("scripts/olmo32b_split_decoder_graph.py"),Path("scripts/bench_olmo32b_static_gather_decode.py"),
             Path("src/drydistill/compact_projection_prefill.py"),Path("src/drydistill/olmo_rope.py"),
             ORIGINAL/"protocol.json",ORIGINAL/"parity.json",ORIGINAL/"mixed_parity.json",quality,
             accepted.REPORT/"outcome.json",CHECKPOINT/"vocab_branch.json",CHECKPOINT/"overlay.json",
             CHECKPOINT/"tokenizer.json")
    plan={"role":ROLE,"model":str(CHECKPOINT),"parameters":manifest["physical_parameters"],
          "devices":list(map(str,devices)),"split_after_layer":32,"dtype":"BF16","greedy_steps":audit.resident.STEPS,
          "b1":legacy["requests"][0],"mixed":legacy["mixed"],
          "scope":"Existing B1 3584+24 workload, plus causal B2-to-B1 active row selection; parity-only audit.",
          "source_sha256":{str(p):audit.experiment.shared.sha256(p) for p in sources}}
    if (output/"protocol.json").exists():
        raise ValueError("Choose a new compatibility result directory")
    audit.dump(output/"protocol.json",plan)
    return plan


def exact_only(reference,candidate):
    audit_log=audit.resident.check_exact(reference,candidate)
    for side in ("native","cached"):
        audit_log[side]={k:audit_log[side][k] for k in ("delivered","calls") if k in audit_log[side]}
    return audit_log


@torch.inference_mode()
def run(output,devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan=freeze(output,devices)
    started=perf_counter()
    model=accepted.anchors.load(CHECKPOINT,devices)
    receipt=audit.spectral.previous.control.physical_receipt({"student":model},devices)
    if receipt["models"]["student"]["parameters"]!=plan["parameters"]:
        raise ValueError("The accepted physical parameter count changed on strict reload")
    receipt["strict_load_seconds"]=perf_counter()-started
    audit.dump(output/"residency.json",receipt)
    print("Accepted 1280 physical model strictly loaded on both devices",flush=True)
    prompt=torch.tensor([plan["b1"]["ids"]],device=devices[0])
    mixed=torch.tensor(plan["mixed"]["ids"],device=devices[0])
    with audit.experiment.shared.olmo_layer_rope(model):
        runtime=ActiveBatch(model)
        shapes={batch:[list(t.shape) for t in runtime.split[batch].blocks[0].before.inputs] for batch in (1,2)}
        if shapes[1][0]!=[1,1,5120]:
            raise ValueError("The native B1 path must use an actual one-row graph")
        audit.dump(output/"buffers.json",shapes)
        native=audit.resident.stream(model,prompt,devices,audit=True)
        proofs={}
        for role,split,expected in (
            ("same_weight_static_gather",False,(64,1472,0,0,0,0,0)),
            ("same_weight_split_graph",True,(64,0,0,1472,1472,0,0))):
            start=runtime.counts
            with runtime.active(1,use_split=split):
                observed=audit.resident.stream(model,prompt,devices,audit=True)
            calls=tuple(b-a for a,b in zip(start,runtime.counts,strict=True))
            if calls!=expected:
                raise ValueError(f"Unexpected fast-path coverage in {role}: {calls} != {expected}")
            observed[0]["calls"]=calls
            proofs[role]=exact_only(native,observed)
            del observed
        del native
        audit.dump(output/"b1_parity.json",proofs)
        print("B1 full native/eager parity and actual graph coverage passed",flush=True)
        ordinary,prior_boundary=b1.mixed_request(model,mixed,runtime,False)
        accelerated,new_boundary=b1.mixed_request(model,mixed,runtime,True)
        result=exact_only(ordinary,accelerated)
        result["pre_selection_b2_kv_elements"]=b1.same_boundary(prior_boundary,new_boundary)
        audit.dump(output/"mixed_parity.json",result)
        print("Physical B2-to-B1 cache continuation passed",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=REPORT)
    args=cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for index in (5,6):
            handle=locks.enter_context((audit.experiment.base.ROOT.parent/f"cuda{index}.lease").open("r+"))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.output,[torch.device("cuda:5"),torch.device("cuda:6")])
