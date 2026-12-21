"""Compare the prior single-row edit on the exact same neutral source histories."""

from pathlib import Path

import torch

from scripts import audit_olmo31_sorting_context_guard as capture
from scripts.ifeval_run import sha,write_json


def run(gpu):
    plan,_ = capture.sorting.frozen_candidate()
    locked = capture.freeze()
    receipt = capture.REPORT/"fit_activations.json"
    reference = capture.study.leases.pinned(receipt)
    records = capture.cases(locked,"fit")
    with capture.study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net,tok = capture.study.open_role(plan,"paired_column",device)
        observed,_,_ = capture.generate(net,tok,records,locked,plan["stops"])
    comparison = {}
    for a,b in zip(reference["rows"],observed,strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Original source case order changed")
        comparison[a["id"]] = {
            "same_path":a["tokens"]==b["tokens"] and a["natural_eos"]==b["natural_eos"],
            "first_difference":next((j for j,(v,w) in enumerate(zip(a["tokens"],b["tokens"])) if v!=w),None),
            "old_pass":a["correct"],"single_row_pass":b["correct"],
        }
    write_json(capture.REPORT/"single_row_cold_neutral.json",{
        "pins":{str(p):sha(p) for p in (Path(__file__),capture.LOCK,receipt,capture.sorting.CANDIDATE)},
        "comparison":comparison,"rows":observed,"gpu":gpu})
    print("single row exact",sum(q["same_path"] for q in comparison.values()),"/",len(comparison),flush=True)


if __name__=="__main__":
    run(7)
