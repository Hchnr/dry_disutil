"""Allow the full source-constraint span while retaining the original BF16 dose cap."""

from pathlib import Path

import numpy as np
from safetensors import safe_open

from scripts import compile_olmo31_ordering_slot as fit
from scripts.ifeval_run import sha,verify,write_json


LOCK = fit.study.REPORT/"expanded_column_design.json"
PROOF = fit.study.REPORT/"expanded_column_candidate.json"


def compile_weights():
    if PROOF.exists():
        return fit.study.leases.pinned(PROOF)
    plan,design = fit.study.freeze(),fit.protocol()
    limited = fit.study.leases.pinned(fit.PROOF)
    if limited["passed"] or limited["fit"]["relative_l2"]<=design["max_relative_l2"]:
        raise ValueError("Subspace expansion requires the original source-only budget failure")
    specs = {Path(__file__),Path(fit.__file__),fit.DESIGN,fit.PROOF,fit.evidence.LOCK}
    locked = {"pins":{str(p):sha(p) for p in sorted(specs)},
              "scope":"Source-only structural retry. Use the span of every original signed source constraint "
                      "in place of the within-pair directions alone. The minimum-norm solution of a linear "
                      "margin system lies in its row span. Teacher witnesses, constraints, BF16 radius, "
                      "control construction, and all held-out cases remain frozen."}
    if LOCK.exists() and fit.study.leases.pinned(LOCK)!=locked:
        raise ValueError("Cannot change the expanded span protocol")
    write_json(LOCK,locked)
    choices,cases,confirmations,files = fit.confirm(plan)
    if confirmations!=limited["confirmations"]:
        raise ValueError("Changed source witness set")
    spec = plan["models"]["fixed_masked"]
    parent = Path(spec["path"])
    verify(parent/"model.safetensors",spec["weights_sha256"])
    token = choices["token"]
    with safe_open(parent/"model.safetensors",framework="pt",device="cpu") as model:
        old = model.get_slice(fit.ROW)[token:token+1].double().numpy()[0]
    _,mean,states,gaps,sense = fit.constraints(plan,token,cases,confirmations)
    normalized = states/np.linalg.norm(states,axis=1,keepdims=True)
    audit,rows = fit.calculate(old,normalized,mean,states,gaps,sense,design)
    print("full constraint span",audit,flush=True)
    record = {"pins":{str(p):sha(p) for p in (LOCK,*files)},"token":token,
              "fit":audit,"confirmations":confirmations,"passed":False}
    if audit["passed"]:
        record["models"] = {}
        for role,row in rows.items():
            record["models"][role] = fit.export(parent,role,token,row)
            record["models"][role]["changed_coordinates"] = int(np.count_nonzero(row-old))
            print("sealed native output row",role,record["models"][role],flush=True)
        record["passed"] = True
    write_json(PROOF,record)
    return record


if __name__=="__main__":
    compile_weights()
