"""Build the guarded physical row only when source and native constraints fit."""

from pathlib import Path

import numpy as np
import torch

from scripts import compile_olmo31_sorting_context_guard as guard
from scripts.ifeval_run import sha,write_json


study,original = guard.study,guard.original


def run():
    if guard.PROOF.exists():
        return study.leases.pinned(guard.PROOF)
    plan = study.freeze()
    design = guard.design()
    candidate = study.leases.pinned(guard.capture.sorting.CANDIDATE)
    pid = Path(__file__)
    receipt = guard.REPORT/"fit_activations.json"
    trace = study.leases.pinned(receipt)
    binary = guard.WORK/"fit_activations.npz"
    old = guard.row_from(plan["models"]["fixed_masked"],candidate["token"])
    previous = guard.row_from(candidate["models"]["paired_column"],candidate["token"])
    source_lock,source_cases,confirmations,existing = original.confirm(plan)
    if candidate["token"]!=source_lock["token"] or candidate["confirmations"]!=confirmations:
        raise ValueError("The verified ordering witness set changed")
    _,_,x,gaps,sign = original.constraints(plan,candidate["token"],source_cases,confirmations)
    with np.load(binary,allow_pickle=False) as window:
        states = torch.from_numpy(window["states"]).view(torch.bfloat16).double().numpy()
        marks = window["marks"]
    if len(states)!=trace["positions"] or len(states)!=len(marks):
        raise ValueError("The source activation bundle has incomplete positions")
    proposal,metrics = guard.solve(old,previous,x,gaps,sign,states,marks,candidate["token"],design)
    proof = {"pins":{str(f):sha(f) for f in (pid,guard.LOCK,receipt,guard.capture.sorting.CANDIDATE,*existing)},
             "positions":trace["positions"],"mechanism":metrics,"passed":False,
             "token":candidate["token"],"source_confirmations":confirmations}
    print("Guard solve",metrics,flush=True)
    if metrics["passed"]:
        base = Path(plan["models"]["fixed_masked"]["path"])
        spec = original.export(base,guard.ROLE,candidate["token"],proposal)
        spec["changed_coordinates_from_fixed"] = int(np.count_nonzero(proposal!=old))
        spec["changed_coordinates_from_unguarded"] = int(np.count_nonzero(proposal!=previous))
        spec["guard_relative_l2"] = float(np.linalg.norm(proposal-old)/np.linalg.norm(old))
        proof["model"] = spec
        proof["passed"] = True
    write_json(guard.PROOF,proof)
    return proof


if __name__=="__main__":
    print(run(),flush=True)
