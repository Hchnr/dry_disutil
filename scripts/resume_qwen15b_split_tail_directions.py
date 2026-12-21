"""Resume an immutable split-direction model with its archived tokenizer role."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
import score_qwen15b_split_tail_directions as frozen
from score_qwen15b_retied_output_tail import ARM as TOKENIZER_ROLE
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    cli.add_argument("--report",type=Path,default=frozen.REPORT)
    cli.add_argument("--work",type=Path,default=frozen.WORK)
    args=cli.parse_args()
    plan=args.report/"plan.json"
    artifact=args.report/"construction.json"
    if sha256(plan)!=read(artifact)["plan_sha256"]:
        raise ValueError("The physically verified artifact has a different preregistration")
    save(args.report/"evaluation_role_adapter.json",{"plan_sha256":sha256(plan),"construction_sha256":sha256(artifact),
         "script_sha256":sha256(__file__),"scope":"Populate missing historical tokenizer role key for known C4 input "
                   "reconstruction. The reconstructed tokenizer is the same byte-identical file and each locked "
                   "document token hash is verified. Do not change model weights, data, score semantics, or gate."})
    torch.set_float32_matmul_precision("highest")
    args.action="run"
    with patch.object(frozen,"SOURCE_TOKENIZER",TOKENIZER_ROLE,create=True):
        frozen.run(args)
