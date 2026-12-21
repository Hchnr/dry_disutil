"""Test the development closure diagnostic on the already sealed new code functions."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_opening_row_reuse as temporal
from scripts import eval_olmo31_contract_wording_control as wording
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

study = temporal.study
REPORT = temporal.REPORT/"fresh_confirmation"
WORK = temporal.WORK/REPORT.name
LOCK = REPORT/"protocol.json"
VIEWS = ("fresh_matched", "legacy_direct")
READ = study.READ


def freeze():
    p = wording.freeze()
    prior = [wording.REPORT/f"math_forward_fresh_{v}.json" for v in VIEWS]
    for file in prior:
        receipt = READ(file)
        verify(wording.LOCK, receipt["protocol_sha256"])
        verify(receipt["raw"], receipt["raw_sha256"])
    pins = (Path(__file__),study.LOCK,wording.LOCK,wording.ROWS,temporal.LOCK,*prior)
    q = {"pins":{str(f):sha(f) for f in pins}, "views":list(VIEWS),
         "scope":"Use the same natural opening and all frozen new functions in both wordings. Revert only "
                 "the single delimiter-row value after the prompt prefill. No generation token is forced "
                 "and no weight is learned. The matched baseline trajectories were generated previously."}
    if LOCK.exists() and READ(LOCK) != q:
        raise ValueError("The held row-use probe changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, q)
    return p


@torch.inference_mode()
def run(p, device):
    net, tok = study.load(p,p["models"]["math_forward"],device)
    target = p["targets"]["fenced"]
    edited = net.lm_head.weight[target].clone()
    with ExitStack() as stack:
        base = Checkpoint(stack,p["models"]["math31"]).tensor("lm_head.weight")[target].to(device)
    cases_by_view=READ(wording.ROWS)["fresh"]
    shape = p["shape"]["fresh"]
    counts = {}
    with decoder_layer_rope():
        decoder=temporal.TimedRowDecoder(net,edited,base,target,None,batch=p["batch"],
                   physical_batch=p["batch"],context=shape["context"],max_prompt=shape["prompt_width"])
        for view in VIEWS:
            receipt = wording.REPORT/f"math_forward_fresh_{view}.json"
            before={q["id"]:q for q in READ(READ(receipt)["raw"])}
            rows=cases_by_view[view]
            out=[]
            for i in range(0,len(rows),p["batch"]):
                out.extend(study.packet(decoder,tok,rows[i:i+p["batch"]],p,"fresh"))
            if any(q["tokens"][:1]!=before[q["id"]]["tokens"][:1] for q in out):
                raise ValueError("The natural opener changed in a decode-only intervention")
            raw=WORK/f"{view}.json"
            study.SAVE(raw,out)
            counts[view]={"before_executed":sum(q["correct"] for q in before.values()),
                          "after_executed":sum(q["correct"] for q in out),
                          "after_joint":sum(q["all_three"] for q in out),
                          "before_closed_without_body":sum(temporal.early_closure(tok,q) for q in before.values()),
                          "after_closed_without_body":sum(temporal.early_closure(tok,q) for q in out),
                          "after_gains":[q["id"] for q in out if q["correct"] and not before[q["id"]]["correct"]],
                          "after_losses":[q["id"] for q in out if before[q["id"]]["correct"] and not q["correct"]],
                          "raw":str(raw),"sha256":sha(raw)}
            print(view,counts[view],flush=True)
    write_json(REPORT/"paired.json",{"protocol_sha256":sha(LOCK),"counts":counts})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,default=2)
    cfg=cli.parse_args()
    p=freeze()
    lease=study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{cfg.gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        device=torch.device(f"cuda:{cfg.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32=False
        run(p,device)
