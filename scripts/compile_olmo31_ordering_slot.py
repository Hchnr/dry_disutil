"""Compile one physical BF16 output row from verified paired teacher alternatives."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import LinearConstraint, minimize
import torch

from scripts import audit_olmo31_ordering_slot_alternatives as evidence
from scripts.ifeval_run import sha, verify, write_json


study = evidence.study
DESIGN = study.REPORT/"column_design.json"
PROOF = study.REPORT/"column_candidate.json"
DEST = ("paired_column","matched_mean")
ROW = "lm_head.weight"


def protocol():
    if DESIGN.exists():
        return study.leases.pinned(DESIGN)
    lock = {"pins":{str(p):sha(p) for p in (Path(__file__),study.LOCK,evidence.LOCK)},
            "min_donors":2,"min_functions":2,"approximate_margin_guard":.18,"max_relative_l2":.04,
            "max_control_norm_error":.015,"direction_rank_floor":1e-7,
            "scope":"Fit one BF16 row using only verified free downstream source alternatives and paired "
                    "student-state contrasts. Preserve every native visiting action. The in-span solution "
                    "is compared with a mean direction at the same realized BF16 norm. Both must be sealed "
                    "before even baseline holdout scoring."}
    initial = study.REPORT/"column_design.pre_writeback.json"
    if initial.exists():
        fields = lambda value:{k:v for k,v in value.items() if k!="pins"}
        if fields(study.READ(initial)) != fields(lock):
            raise ValueError("Checkpoint writing changed the frozen fitting specification")
        lock["pins"][str(initial)] = sha(initial)
    write_json(DESIGN,lock)
    return lock


def confirm(plan):
    locked = study.leases.pinned(evidence.LOCK)
    source = study.cases(plan,"source")
    result = {}
    files = []
    for role in study.ROLES:
        path = study.REPORT/f"{role}_alternatives.json"
        data = study.leases.pinned(path)
        files.append(path)
        if data["role"] != role:
            raise ValueError("Alternative does not bind its source model")
        passed = set(locked["choices"][role])
        for shape in plan["shapes"]:
            rows = data["details"][str(shape)]
            passed &= {q["id"] for q in rows["rows"] if q["strict"] and q["tokens"][0]==locked["token"]
                       and q["id"] in rows["changed"]}
        result[role] = passed
    use = result["fixed_masked"] & (result["code31"] | result["math31"])
    confirmations = {q["id"]:sorted(role for role in study.ROLES[1:] if q["id"] in result[role])
                     for q in source if q["id"] in use}
    return locked,source,confirmations,files


def constraints(plan,token,source,confirmations):
    index = {q["family"]:i for i,q in enumerate(source) if q["mode"]=="visit"}
    positive_ids = {q["id"] for q in source if q["mode"]=="index" and q["id"] in confirmations}
    contrasts,means,table,limits,sign = [],[],[],[],[]
    for shape in plan["shapes"]:
        states = np.load(study.WORK/f"fixed_masked_source_b{shape}.npy",allow_pickle=False).astype(np.float64)
        _,rows = evidence.archive("fixed_masked",shape)
        for n,q in enumerate(source):
            row = rows[q["id"]]
            saved = row["scores"].get(str(token))
            if q["id"] in positive_ids:
                opposite = states[index[q["family"]]]
                diff = states[n]-opposite
                contrasts.append(diff/np.linalg.norm(diff))
                means.extend((states[n],opposite))
            else:
                if q["mode"]!="visit" or saved is None:
                    continue
            if saved is None or row["top"][0]==token:
                raise ValueError("A prior winner crossed the intended native comparison")
            table.append(states[n])
            limits.append(evidence.gap(row,token))
            sign.append(1. if q["id"] in positive_ids else -1.)
    return np.stack(contrasts),np.mean(means,axis=0),np.stack(table),np.asarray(limits),np.asarray(sign)


def rounded(old,delta):
    return torch.tensor(old+delta,dtype=torch.bfloat16).double().numpy()


def calculate(old,differences,mean,matrix,gaps,sense,design):
    _,factors,v = np.linalg.svd(np.vstack((differences,mean/np.linalg.norm(mean))),full_matrices=False)
    basis = v[factors>factors[0]*design["direction_rank_floor"]]
    a = (matrix@basis.T)*sense[:,None]
    rhs = gaps*sense+design["approximate_margin_guard"]
    opt = minimize(lambda z:.5*z@z,np.zeros(len(basis)),jac=lambda z:z,
                   constraints=[LinearConstraint(a,rhs,np.inf)],method="SLSQP",
                   options={"ftol":1e-12,"maxiter":250})
    directed = rounded(old,opt.x@basis)
    delta = directed-old
    norm = np.linalg.norm(delta)
    rel = norm/np.linalg.norm(old)
    realized = sense*(matrix@delta-gaps)
    proof = {"rank":len(basis),"solver":opt.message,"relative_l2":float(rel),
             "minimum_source_margin":float(realized.min()),"passed":bool(opt.success and rel<=design["max_relative_l2"]
                                                                       and realized.min()>0)}
    if not proof["passed"]:
        return proof,{}
    direction = mean/np.linalg.norm(mean)
    left,right = 0.,2.*norm
    for _ in range(32):
        level = (left+right)/2
        if np.linalg.norm(rounded(old,level*direction)-old)<norm:
            left = level
        else:
            right = level
    mean_row = min((rounded(old,x*direction) for x in (left,right)),key=lambda w:abs(np.linalg.norm(w-old)-norm))
    proof["control_norm_relative_error"] = float(abs(np.linalg.norm(mean_row-old)/norm-1))
    proof["passed"] &= proof["control_norm_relative_error"] <= design["max_control_norm_error"]
    return proof,{DEST[0]:directed,DEST[1]:mean_row}


def export(parent,role,token,row):
    dest = study.WORK/role
    checkpoint = parent/"model.safetensors"
    if not dest.exists():
        with TemporaryDirectory(dir=study.WORK,prefix="ordering-build-") as root:
            stage = Path(root)
            with safe_open(checkpoint,framework="pt",device="cpu") as original:
                weights = {key:original.get_tensor(key) for key in original.keys()}
                metadata = original.metadata()
                weights[ROW] = weights[ROW].clone()
                weights[ROW][token] = torch.tensor(row,dtype=torch.bfloat16)
                save_file(weights,stage/"model.safetensors",metadata=metadata)
            del weights
            for path in parent.iterdir():
                if path.is_file() and path.suffix not in (".safetensors",".bin"):
                    shutil.copy2(path,stage/path.name)
            stage.rename(dest)
    count,tensors = 0,0
    with safe_open(checkpoint,framework="pt",device="cpu") as base, \
         safe_open(dest/"model.safetensors",framework="pt",device="cpu") as updated:
        if base.keys()!=updated.keys():
            raise ValueError("The physical checkpoint tensor roster changed")
        for name in updated.keys():
            a,b = base.get_tensor(name),updated.get_tensor(name)
            if name==ROW:
                b = b.clone()
                if not torch.equal(b[token].double(),torch.from_numpy(row)):
                    raise ValueError("The new physical row differs from its intended BF16 values")
                b[token] = a[token]
            if a.dtype!=b.dtype or not torch.equal(a.view(torch.uint8),b.view(torch.uint8)):
                raise ValueError(f"Unexpected native tensor change at {name}")
            count += b.numel()
            tensors += 1
    if count != study.PARAMS:
        raise ValueError("The merge changed the native parameter budget")
    return {"path":str(dest),"parameters":count,"tensors":tensors,
            "weights_sha256":sha(dest/"model.safetensors"),"config_sha256":sha(dest/"config.json"),
            "tokenizer_sha256":sha(dest/"tokenizer.json")}


def compile_weights():
    if PROOF.exists():
        return study.leases.pinned(PROOF)
    plan,design = study.freeze(),protocol()
    locked,source,confirmation,files = confirm(plan)
    donors = set().union(*map(set,confirmation.values()))
    record = {"pins":{str(p):sha(p) for p in (DESIGN,study.LOCK,evidence.LOCK,*files)},
              "token":locked["token"],"confirmations":confirmation,"passed":False}
    if len(donors)<design["min_donors"] or len(confirmation)<design["min_functions"]:
        record["reason"] = "Independent teacher alternatives did not qualify"
        write_json(PROOF,record)
        return record
    spec = plan["models"]["fixed_masked"]
    parent = Path(spec["path"])
    verify(parent/"model.safetensors",spec["weights_sha256"])
    with safe_open(parent/"model.safetensors",framework="pt",device="cpu") as model:
        old = model.get_slice(ROW)[locked["token"]:locked["token"]+1].double().numpy()[0]
    inputs = constraints(plan,locked["token"],source,confirmation)
    audit, rows = calculate(old,*inputs,design)
    record["fit"] = audit
    print("fit",audit,flush=True)
    if audit["passed"]:
        manifests = {}
        for role,row in rows.items():
            manifests[role] = export(parent,role,locked["token"],row)
            manifests[role]["changed_coordinates"] = int(np.count_nonzero(row-old))
            print("physical",role,manifests[role],flush=True)
        record["models"] = manifests
        record["passed"] = True
    write_json(PROOF,record)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("protocol","compile"))
    args = cli.parse_args()
    print(protocol() if args.stage=="protocol" else compile_weights(),flush=True)
