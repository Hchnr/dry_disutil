"""Project the verified sorting row into native full-trajectory retention constraints."""

from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.optimize import minimize
import torch

from scripts import audit_olmo31_sorting_context_guard as capture
from scripts import compile_olmo31_ordering_slot as original
from scripts.ifeval_run import sha,verify,write_json


study = capture.study
REPORT, WORK = capture.REPORT,capture.WORK
LOCK = REPORT/"fit_design.json"
PROOF = REPORT/"guarded_row.json"
ROLE = "context_guarded_column"


def design():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    capture.freeze()
    original.protocol()
    files = (Path(__file__),capture.LOCK,original.DESIGN,capture.sorting.CANDIDATE)
    plan = {"pins":{str(p):sha(p) for p in files},"max_relative_l2":.04,"max_rounds":20,
            "guard_round_buffer":.015,"max_added_per_round":12,"rounded_snap_buffer":.02,
            "scope":"Only unchanged paired sorting source constraints and every original greedy action "
                    "on the frozen MBPP training replay. Find the minimum displacement from the previous "
                    "paired row subject to native BF16 winner boundaries. HumanEval responses, MBPP "
                    "canaries, and new ordering families are not inputs to the solver."}
    write_json(LOCK,plan)
    return plan


def row_from(spec,token):
    path = Path(spec["path"])/"model.safetensors"
    verify(path,spec["weights_sha256"])
    with safe_open(path,framework="pt",device="cpu") as tensors:
        return tensors.get_slice(original.ROW)[token:token+1].double().numpy()[0]


def guard_thresholds(marks,token,base_values,buffer):
    raw = torch.arange(65536,dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float().numpy()
    grid = np.unique(raw[np.isfinite(raw)]).astype(np.float64)
    winner, rival, actual, other = marks.T
    keep_sort = winner==token
    edge = np.searchsorted(grid,other)
    if not np.array_equal(grid[edge],other):
        raise ValueError("The frozen competing score was not representable in BF16")
    integer = np.where(keep_sort,edge+(token>rival),edge-(token<rival))
    neighbor = integer + np.where(keep_sort,-1,1)
    boundary = .5*(grid[integer]+grid[neighbor])
    sign = np.where(keep_sort,1.,-1.)
    rhs = sign*(boundary-base_values)+buffer
    drift = np.abs(base_values-actual)
    if not np.isfinite(rhs).all() or np.max(drift)>.26:
        raise ValueError("Recorded target score and actual raw BF16 row are not aligned")
    return sign,rhs,drift


def solve(old,previous,source,source_gap,source_sign,guard,guard_marks,token,plan):
    source_plan = original.protocol()
    a = np.concatenate((source*source_sign[:,None],guard))
    polarity,rhs,drift = guard_thresholds(guard_marks,token,guard@old,plan["guard_round_buffer"])
    a[len(source):] *= polarity[:,None]
    b = np.concatenate((source_gap*source_sign+source_plan["approximate_margin_guard"],rhs))
    baseline = np.concatenate((np.arange(len(source)),np.array([],dtype=np.int64)))
    active = baseline.tolist()
    buffer = np.zeros(len(b))
    rounds = []
    proposal = previous.copy()
    old_l2 = np.linalg.norm(old)
    for round_no in range(plan["max_rounds"]+1):
        margin = a@(proposal-old)-b
        bad = np.flatnonzero(margin<0.)
        rel = np.linalg.norm(proposal-old)/old_l2
        rounds.append({"round":round_no,"active":len(active),"guard_violations":int((bad>=len(source)).sum()),
                       "source_violations":int((bad<len(source)).sum()),"minimum_margin":float(margin.min()),
                       "relative_l2":float(rel)})
        if not len(bad):
            return proposal,{"passed":bool(rel<=plan["max_relative_l2"]),"rounds":rounds,
                             "max_dot_to_actual_bf16_error":float(drift.max())}
        if round_no==plan["max_rounds"]:
            break
        order = bad[np.argsort(margin[bad],kind="stable")[:plan["max_added_per_round"]]]
        for index in order:
            if int(index) not in active:
                active.append(int(index))
            else:
                buffer[index] += plan["rounded_snap_buffer"]
        x = a[active]
        lengths = np.linalg.norm(x,axis=1)
        normal = x/lengths[:,None]
        limit = (b[active]+buffer[active]-x@(previous-old))/lengths
        gram = normal@normal.T

        def value(lam):
            step = gram@lam
            return .5*float(lam@step)-float(lam@limit),step-limit

        opt = minimize(value,np.zeros(len(active)),jac=True,method="L-BFGS-B",
                       bounds=[(0,None)]*len(active),options={"gtol":1e-10,"ftol":1e-13,"maxiter":2500})
        proposal = original.rounded(previous,opt.x@normal)
        rounds[-1]["solver"] = str(opt.message)
    return proposal,{"passed":False,"rounds":rounds,"max_dot_to_actual_bf16_error":float(drift.max())}
