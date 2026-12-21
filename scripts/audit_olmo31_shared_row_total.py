"""Isolate the third shared row on one newly observed arithmetic first fork."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts import audit_olmo31_shared_row_modes as modes
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = modes.REPORT / "total_row"
WORK = modes.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ID = "shared-row-lift"
ROW = 2860
ROLES = ("only_total", "without_total")


def freeze():
    old = modes.READ(modes.LOCK)
    observations = [modes.REPORT / f"canonical_{role}.json" for role in old["new_roles"]]
    for f in observations:
        data = modes.READ(f)
        verify(modes.LOCK, data["protocol_sha256"])
        verify(data["json"], data["json_sha256"])
    plan = {
        "pins": {str(p): sha(p) for p in (modes.LOCK, Path(__file__).resolve(), *observations)},
        "case": ID, "row": ROW, "roles": list(ROLES), "views": list(modes.VIEWS),
        "scope": "Post-hoc diagnostic for the already observed new canonical arithmetic failure. "
                 "Use the two existing prompts and original B8 shape with raw row substitutions in memory. "
                 "Measure complete natural greedy continuations and score exact boxed integer with EOS. "
                 "No fit, parameter search, prompt change, or exported model.",
    }
    if LOCK.is_file():
        if modes.READ(LOCK) != plan:
            raise ValueError("The total-row diagnostic changed")
    else:
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return old, plan


@torch.inference_mode()
def run(old, plan, role, gpu):
    base, _, _, spec, *_ = modes.setup()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = modes.public.study.load(base, base["models"]["math_forward"], device)
    with ExitStack() as stack:
        endpoint = Checkpoint(stack, spec).tensor("lm_head.weight")
        if role == "only_total":
            head = model.lm_head.weight.clone()
            head[ROW] = endpoint[ROW].to(device)
        else:
            head = endpoint.to(device)
            head[ROW] = model.lm_head.weight[ROW]
    data = {}
    for view in plan["views"]:
        question, = (x for x in old["novel_cases"][view] if x["id"] == ID)
        item = modes.make_item(question, None, None, view, "math_novel", "forward", tok)
        rows, _, _ = modes.replay(model, head, tok, base, [item], old["novel_shapes"][view],
                                  view, False, False)
        data[view] = rows[0]
    target = WORK / f"{role}.json"
    write_json(target, data)
    write_json(REPORT / f"{role}.json", {"protocol_sha256": sha(LOCK), "raw": str(target),
                                        "raw_sha256": sha(target), "role": role})


def compare(old, plan):
    outputs = {}
    for role in ROLES:
        p = modes.READ(REPORT / f"{role}.json")
        verify(LOCK, p["protocol_sha256"])
        verify(p["raw"], p["raw_sha256"])
        outputs[role] = modes.READ(p["raw"])
    summary = {}
    for view in plan["views"]:
        refs = {}
        for role in old["new_roles"]:
            f = modes.READ(modes.REPORT / f"{view}_{role}.json")
            verify(modes.LOCK, f["protocol_sha256"])
            verify(f["json"], f["json_sha256"])
            q, = (x for x in modes.READ(f["json"])["trajectories"] if x["id"] == ID)
            refs[role] = q
        summary[view] = {}
        for role, q in (refs | {m: outputs[m][view] for m in ROLES}).items():
            summary[view][role] = {
                "strict": q["strict"], "finish": q["finish"], "length": len(q["tokens"]), "first": q["first"],
                "exact_trajectory": {r: (q["tokens"], q["finish"]) == (x["tokens"], x["finish"])
                                     for r, x in refs.items()}}
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "cases": summary})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", "compare", *ROLES))
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    old, plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    elif args.role == "compare":
        compare(old, plan)
    else:
        study = modes.public.study
        lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(old, plan, args.role, args.gpu)
