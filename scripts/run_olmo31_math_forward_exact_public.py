"""Load the frozen Q/K student and run its intact public math or code pairing."""

import argparse
import fcntl
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import olmo31_math_forward_exact_qk as study


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("partition",choices=("math","code"))
    cli.add_argument("--device",type=int,choices=(4,5),required=True)
    args=cli.parse_args()
    plan=study.freeze()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    lease=study.old.archive.base.ROOT.parent/f"cuda{args.device}.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.object(study.prior,"Tokenizer",Tokenizer,create=True),patch.multiple(
            study.prior,REPORT=study.REPORT,WORK=study.WORK,OUT=study.OUT,LOCK=study.LOCK,ROLE=study.ROLE
        ):
            study.prior.suite(plan,args.partition,device)
