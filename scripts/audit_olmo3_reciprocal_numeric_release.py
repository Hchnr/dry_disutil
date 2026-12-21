"""Independently audit a numeric extension and replay frozen code checks."""

import argparse
import fcntl
from unittest.mock import patch

import torch

from scripts import audit_olmo3_conditioned_teacher_readout as auditor
from scripts import eval_olmo3_reciprocal_numeric_holdout as bench
from scripts import olmo3_reciprocal_numeric_release as math
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts.ifeval_run import sha, verify, write_json


def physical(plan):
    candidate = bench.read(bench.MATH)
    verify(math.DRAFT, candidate["protocol_sha256"])
    verify(math.RAW, candidate["fit_sha256"])
    with patch.object(auditor.transfer,"REPORT",bench.REPORT), patch.multiple(
        panel,JOINT="math_release",freeze=lambda: {"baseline":plan["models"]["joint"]}
    ):
        auditor.audit()


@torch.inference_mode()
def regress(plan, gpu):
    config = math.freeze()
    parent = panel.freeze()
    sets = {"prior_repairs":config["guards"],"earlier_code_holdout":parent["cases"]["check"]}
    device = torch.device(f"cuda:{gpu}")
    runs = {}
    with (bench.WORK.parents[3]/f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        for role in ("joint","math_release"):
            net,tok = bench.open_model(plan,role,device)
            runs[role] = {name:panel.generate(net,tok,cases,parent) for name,cases in sets.items()}
            del net
    paired = {}
    for name in sets:
        rows = list(zip(runs["joint"][name],runs["math_release"][name],strict=True))
        if not all(x["id"] == y["id"] for x,y in rows):
            raise ValueError("Mismatched program IDs in the native paired check")
        paired[name] = {"n":len(rows),"base":sum(x["strict"] for x,y in rows),"new":sum(y["strict"] for x,y in rows),
                        "same_with_terminal":sum((x["tokens"],x["terminal"])==(y["tokens"],y["terminal"]) for x,y in rows),
                        "wins":[x["id"] for x,y in rows if not x["strict"] and y["strict"]],
                        "losses":[x["id"] for x,y in rows if x["strict"] and not y["strict"]]}
    raw = bench.WORK/"math_release_code_regression.json"
    write_json(raw,runs)
    write_json(bench.REPORT/raw.name,{"raw_sha256":sha(raw),"candidate_sha256":sha(bench.MATH),"gpu":gpu,"comparisons":paired})
    print(paired,flush=True)


def replica(plan):
    """Repeat the GPU4-assigned cases on the already registered GPU3 hardware."""
    gpu=3
    sibling=bench.WORK/"second_half_on_gpu3"
    sibling.mkdir(parents=True,exist_ok=True,mode=0o700)
    location=bench.REPORT/"second_half_replica_protocol.json"
    registered={"source_protocol_sha256":sha(bench.LOCK),"replica_script_sha256":sha(__file__),
                "source_case_assignment_gpu":4,"matched_replica_gpu":gpu,
                "ordered_ids":[q["id"] for q in bench.cases_on(plan,"holdout",4)],
                "fitting_scope":"Evaluation only. Neither GPU3 half is an input to the support intervention.",
                "purpose":"Run the separately registered same-device replica while the primary GPU4 fitting lease is busy."}
    if location.exists() and bench.read(location)!=registered:
        raise ValueError("The second-half replica registration changed")
    if not location.exists():
        write_json(location,registered)
    cases_on=bench.cases_on
    with (bench.WORK.parents[3]/"cuda3.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        with patch.multiple(bench,WORK=sibling,cases_on=lambda pl,sp,_g:cases_on(pl,sp,4)):
            for role in ("baseline","joint"):
                bench.evaluate(plan,role,"holdout",gpu)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions=cli.add_mutually_exclusive_group()
    actions.add_argument("--old-code-gpu",type=int,choices=(3,4))
    actions.add_argument("--arithmetic-replica",action="store_true")
    args = cli.parse_args()
    p = bench.freeze()
    if args.old_code_gpu is not None:
        regress(p,args.old_code_gpu)
    elif args.arithmetic_replica:
        replica(p)
    else:
        physical(p)
