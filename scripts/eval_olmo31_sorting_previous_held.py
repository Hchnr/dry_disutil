"""Measure whether context protection retains the previously demonstrated sorting transfer."""

import torch
from drydistill import generation

from scripts import eval_olmo31_ordering_signature as signature
from scripts import eval_olmo31_sorting_context_guard as current
from scripts.ifeval_run import sha,write_json


def run(gpu):
    study = current.study
    cold = study.leases.pinned(current.COLD)
    if not cold["passed"]:
        raise ValueError("Already published holdout evaluation still requires cold source retention")
    plan = current.models()
    records = study.cases(plan,"holdout")
    corpus = study.leases.pinned(signature.LOCK)
    full_code = study.READ(signature.CASES)
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model,tok = study.open_role(plan,current.candidate.ROLE,device)
        shapes = {}
        for shape in plan["shapes"]:
            rows,_ = study.generate(model,tok,records,plan,shape)
            shapes[str(shape)] = rows
            print("previous independent",shape,current.guard.sorting.counts(rows),flush=True)
        decoded = study.original.generate(model,tok,full_code,
                                          plan | {"batch":corpus["batch"],"cap":corpus["cap"]})
        full = []
        for case,row in zip(full_code,decoded,strict=True):
            result = generation.score(case,tok.decode(row["tokens"],skip_special_tokens=False))
            full.append(row | {"mode":case["mode"],"correct":bool(result["correct"]),
                               "strict":bool(result["correct"]) and row["finish"]=="eos",
                               "score":result["verdict"]})
        print("signature",current.guard.sorting.counts(full),flush=True)
    refs = (current.COLD,current.candidate.PROOF,study.LOCK,signature.LOCK)
    write_json(current.REPORT/"previous_held_regression.json",{"pins":{str(p):sha(p) for p in refs},
                   "gpu":gpu,"shapes":shapes,"signature":full,
                   "scope":"Previously reported held-out tests re-evaluated after protection fitting. "
                           "These known outcomes were not used for the guard."})


if __name__=="__main__":
    run(0)
