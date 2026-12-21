"""Compile competing output rows under the same total BF16 displacement budget."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import minimize
import torch
from torch.nn.functional import linear

from scripts import compile_olmo31_sorting_context_guard as single
from scripts.ifeval_run import sha,verify,write_json


study,guard,original = single.study,single.capture,single.original
REPORT,WORK = single.REPORT,single.WORK
LOCK,PROOF = REPORT/"balanced_design.json",REPORT/"balanced_rows.json"
ROLE = "context_balanced_rows"


def source_winners(plan):
    locked,cases,qualified,files = original.confirm(plan)
    choices = []
    for shape in plan["shapes"]:
        receipt,outcomes = original.evidence.archive("fixed_masked",shape)
        files.append(receipt)
        states = np.load(study.WORK/f"fixed_masked_source_b{shape}.npy",allow_pickle=False)
        for i,case in enumerate(cases):
            outcome = outcomes[case["id"]]
            best = outcome["top"][0]
            if case["id"] in qualified:
                choices.append((states[i],locked["token"],best,True))
            elif case["mode"]=="visit":
                choices.append((states[i],best,best,False))
    ids = sorted({locked["token"],*(best for _,_,best,positive in choices if positive)})
    return ids,choices,files,qualified


def freeze(plan):
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    failed = study.leases.pinned(single.PROOF)
    if failed["passed"]:
        raise ValueError("The single-row physical admission failure is required")
    ids,_,receipt_paths,_ = source_winners(plan)
    paths = (Path(__file__),single.PROOF,single.LOCK,guard.LOCK,original.DESIGN,*receipt_paths)
    lock = {"pins":{str(p):sha(p) for p in paths},"editable":ids,
            "max_relative_l2":.04,"source_margin":.18,"guard_margin":.035,"snap_guard":.025,
            "max_rounds":28,"max_new_violations":24,
            "scope":"Use the union of the sort action and its original winning rivals on confirmed "
                    "training pairs. Preserve every fixed attention/cache trajectory action and visit "
                    "source winner under one shared Frobenius cap (4 percent of the original sorting row "
                    "norm). No changes to the paired or neutral fitting cases and no evaluation feedback."}
    write_json(LOCK,lock)
    return lock


@torch.inference_mode()
def native_head(states,head,ids,gpu):
    rows,others = [],[]
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        weight = head.to(device)
        selector = torch.tensor(ids,device=device)
        for start in range(0,len(states),32):
            x = torch.from_numpy(states[start:start+32]).to(device,dtype=torch.bfloat16)
            logits = linear(x,weight)
            rows.append(logits[:,selector].float().cpu().numpy())
            logits[:,selector] = -torch.inf
            others.append(logits.max(-1).values.float().cpu().numpy())
    return np.concatenate(rows),np.concatenate(others)


def inequalities(states,desired,own,uneditable,ids,source_count,lock):
    table = {t:i for i,t in enumerate(ids)}
    editor,target,rival,base = [],[],[],[]
    for i,t in enumerate(desired):
        slot = table.get(int(t),-1)
        contenders = range(len(ids)) if slot<0 else (*range(len(ids)),-1)
        margin = lock["source_margin"] if i<source_count else lock["guard_margin"]
        for rival_index in contenders:
            if slot==rival_index:
                continue
            goal = uneditable[i] if slot<0 else own[i,slot]
            other = uneditable[i] if rival_index<0 else own[i,rival_index]
            editor.append(i)
            target.append(slot)
            rival.append(rival_index)
            base.append(other-goal+margin)
    return np.asarray(editor),np.asarray(target),np.asarray(rival),np.asarray(base)


def solve(states,old,indices,source_count,token,ids,lock):
    index,pos,neg,b = indices
    num_rows,width = old.shape
    rows = old.copy()
    scale = np.linalg.norm(old[ids.index(token)])
    active = np.flatnonzero(index<source_count).tolist()
    update = np.zeros(len(b))
    trace = []
    for epoch in range(lock["max_rounds"]+1):
        change = states@(rows-old).T
        change = np.column_stack((change,np.zeros(len(change))))
        margin = change[index,pos]-change[index,neg]-b
        failed = np.flatnonzero(margin<0.)
        relative = float(np.linalg.norm(rows-old)/scale)
        trace.append({"round":epoch,"active":len(active),"positive_or_literal_violations":int((index[failed]<source_count).sum()),
                      "training_guard_violations":int((index[failed]>=source_count).sum()),"relative_l2":relative,
                      "min_margin":float(margin.min())})
        if not len(failed) or epoch==lock["max_rounds"]:
            return rows,{"passed":not len(failed) and relative<=lock["max_relative_l2"],"rounds":trace}
        for j in failed[np.argsort(margin[failed],kind="stable")[:lock["max_new_violations"]]]:
            if int(j) in active:
                update[j] += lock["snap_guard"]
            else:
                active.append(int(j))
        selected = states[index[active]]
        a = np.zeros((len(active),num_rows,width))
        for k,which in enumerate(active):
            if pos[which]>=0:
                a[k,pos[which]] = selected[k]
            if neg[which]>=0:
                a[k,neg[which]] = -selected[k]
        flat = a.reshape(len(active),-1)
        length = np.linalg.norm(flat,axis=1)
        normalized = flat/length[:,None]
        rhs = (b[active]+update[active])/length
        gram = normalized@normalized.T

        def value(lam):
            result = gram@lam
            return .5*float(lam@result)-float(lam@rhs),result-rhs

        opt = minimize(value,np.zeros(len(rhs)),jac=True,method="L-BFGS-B",bounds=[(0,None)]*len(rhs),
                       options={"gtol":1e-10,"ftol":1e-13,"maxiter":2500})
        rows = original.rounded(old,(opt.x@normalized).reshape(old.shape))
        trace[-1]["dual_solver"] = str(opt.message)
    raise AssertionError("Finite optimization loop did not return")


def export(spec,ids,rows):
    parent = Path(spec["path"])
    source = parent/"model.safetensors"
    dest = WORK/ROLE
    select = torch.tensor(ids)
    selected = torch.tensor(rows,dtype=torch.bfloat16)
    if not dest.exists():
        with TemporaryDirectory(dir=WORK,prefix="balanced-staging-") as prefix:
            stage = Path(prefix)
            with safe_open(source,framework="pt",device="cpu") as baseline:
                weights = {name:baseline.get_tensor(name) for name in baseline.keys()}
                weights[original.ROW] = weights[original.ROW].clone()
                weights[original.ROW][select] = selected
                save_file(weights,stage/"model.safetensors",metadata=baseline.metadata())
            del weights
            for path in parent.iterdir():
                if path.is_file() and path.suffix not in (".safetensors",".bin"):
                    shutil.copy2(path,stage/path.name)
            stage.rename(dest)
    count = 0
    written = dest/"model.safetensors"
    with safe_open(source,framework="pt",device="cpu") as baseline, \
         safe_open(written,framework="pt",device="cpu") as updated:
        if updated.keys()!=baseline.keys():
            raise ValueError("Checkpoint tensor keys changed")
        for name in updated.keys():
            old,new = baseline.get_tensor(name),updated.get_tensor(name)
            if name==original.ROW:
                if not torch.equal(new[select].view(torch.int16),selected.view(torch.int16)):
                    raise ValueError("Published BF16 row values differ")
                new = new.clone()
                new[select] = old[select]
            if old.dtype!=new.dtype or not torch.equal(old.view(torch.uint8),new.view(torch.uint8)):
                raise ValueError(f"Unexpected BF16 change in {name}")
            count += new.numel()
    if count!=study.PARAMS:
        raise ValueError("The original physical size was not preserved")
    return {"path":str(dest),"parameters":count,"weights_sha256":sha(written),
            "tokenizer_sha256":sha(dest/"tokenizer.json"),"config_sha256":sha(dest/"config.json")}


def build(gpu):
    if PROOF.exists():
        return study.leases.pinned(PROOF)
    plan = study.freeze()
    lock = freeze(plan)
    ids,known,files,qualified = source_winners(plan)
    if ids!=lock["editable"]:
        raise ValueError("Editable row identities changed")
    acquired = REPORT/"fit_activations.json"
    trace = study.leases.pinned(acquired)
    spec = plan["models"]["fixed_masked"]
    file = Path(spec["path"])/"model.safetensors"
    verify(file,spec["weights_sha256"])
    with safe_open(file,framework="pt",device="cpu") as weights:
        head = weights.get_tensor(original.ROW)
        old = head[ids].double().numpy()
    with np.load(WORK/"fit_activations.npz",allow_pickle=False) as recorded:
        guard_states = torch.from_numpy(recorded["states"]).view(torch.bfloat16).float().numpy()
        marks = recorded["marks"]
    states = np.vstack((np.stack([x for x,_,_,_ in known]),guard_states))
    own,uneditable = native_head(states,head,ids,gpu)
    target = guard.freeze()["token"]
    first = len(known)
    token_col = ids.index(target)
    max_native_diff = np.abs(own[first:,token_col]-marks[:,2]).max()
    own[first:,token_col] = marks[:,2]
    for col,t in enumerate(ids):
        same_competitor = marks[:,1]==t
        own[first:,col][same_competitor] = marks[same_competitor,3]
    exact_other = ~np.isin(marks[:,0],ids)
    uneditable[first:][exact_other] = marks[exact_other,3]
    desired = np.concatenate(([value for _,value,_,_ in known],marks[:,0]))
    system = inequalities(states,desired,own,uneditable,ids,first,lock)
    rows,audit = solve(states,old,system,first,target,ids,lock)
    details = {"pins":{str(p):sha(p) for p in (LOCK,acquired,*files)},"editable":ids,"source_confirmations":qualified,
               "source_positions":first,"training_positions":trace["positions"],
               "native_screen_max_sort_logit_difference":float(max_native_diff),"fit":audit,"passed":False}
    print("Multi-row fit",audit,flush=True)
    if audit["passed"]:
        details["model"] = export(spec,ids,rows)
        details["changed_coordinates"] = np.count_nonzero(rows!=old,axis=1).tolist()
        details["passed"] = True
    write_json(PROOF,details)
    return details


if __name__=="__main__":
    print(build(0),flush=True)
