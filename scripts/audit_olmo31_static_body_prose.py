"""Measure native language loss and KL of the static candidate on independent prose."""

import argparse
import fcntl
from pathlib import Path

import torch

from drydistill.width_search import load_variable
from scripts import eval_olmo31_static_body_holdout as hold
from scripts import olmo31_math_forward_gain_transfer as prose
from scripts.ifeval_run import sha, verify, write_json

REPORT = hold.REPORT.parent/"observed_competitors"/"independent_prose"


@torch.inference_mode()
def run(gpu, overlay):
    base,_ = hold.freeze()
    corpus = prose.freeze()
    if overlay:
        branch = prose.exact.REPORT/"static_body_overlay"
        physical = hold.phase.READ(branch/"physical_audit.json")
        report = branch/"long_prose_old_single_row"
        forward = {"path":physical["checkpoint"],"shards":{"model.safetensors":physical["model_sha256"]}}
    else:
        forward = hold.model_spec(base,"forward")
        report = REPORT
    lock = report/"protocol.json"
    initial = hold.model_spec(base,"math_forward")
    record = {"corpus_protocol_sha256":sha(prose.LOCK),"candidate":forward["shards"],"parent":initial["shards"],
              "scope":"Use the 48 previously sealed books and web documents that supplied no hidden states "
                      "to the static fit. Compare both dense checkpoints on exactly the same target positions."}
    report.mkdir(exist_ok=True)
    if lock.exists() and hold.phase.READ(lock) != record:
        raise ValueError("The independent prose audit changed")
    if not lock.exists():
        write_json(lock,record)
    result = report/"scores.json"
    if result.exists():
        verify(lock,hold.phase.READ(result)["protocol_sha256"])
        return
    lease = hold.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        a,_ = hold.study.load(base,initial,device)
        if overlay:
            path = Path(forward["path"])
            for name,digest in forward["shards"].items():
                verify(path/name,digest)
            b = load_variable(path,device)
            if sum(t.numel() for t in b.parameters()) != physical["physical_parameters"]:
                raise ValueError("The portable model changed its parameter count")
        else:
            b,_ = hold.study.load(base,forward,device)
        data = prose.paired(a,b,corpus["check"])
    summary = prose.aggregate(data,corpus,"independent")
    write_json(result,summary|{"protocol_sha256":sha(lock)})
    print(summary["domains"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,default=0)
    cli.add_argument("--overlay",action="store_true")
    args = cli.parse_args()
    run(args.gpu,args.overlay)
