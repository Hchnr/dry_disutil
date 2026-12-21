"""Run unchanged fresh, strict and utility gates for the fixed matched-merge model."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_vocab_low_columns as formal
import score_qwen15b_ffn_matched_merges as trial
import score_qwen15b_vocab_low_columns as fresh
from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT, OUT, BASE = trial.REPORT, trial.OUT, fresh.BASE
STRICT=REPORT/"strict_prior_natural"


def register():
    read=trial.read
    n=read(REPORT/"construction.json")
    gate=read(REPORT/"static_rank_transfer.json")
    if not gate["admitted_for_export"] or n["parameters"]!=read(REPORT/"plan.json")["parameters"]:
        raise ValueError("The fixed physical merge must clear its independent registered PROBE gate")
    sources=(Path(__file__),Path(trial.__file__),REPORT/"construction.json",REPORT/"plan.json",
             REPORT/"fit_merged_selection.json",REPORT/"static_rank_transfer.json",trial.qualified.REPORT/"qualification_receipt.json")
    rule={"source_sha256":{str(p):sha256(p) for p in sources},"candidate":n,"old_base":read(trial.qualified.REPORT/"construction.json"),
          "causal_control":"Same locked structural mask with no BF16 folded update in the independent registered training PROBE. "
                           "The published merged artifact alone is the sole natural candidate.",
          "new_text_gate":"Original Russian/Chinese true tail exposed paired <=+0.50%; ordinary Arabic and "
                          "C4 upper <=+0.25% versus the fully-qualified 3.080678% model. Original strict/utility apply only if admitted."}
    OUT.mkdir(exist_ok=True)
    lock=OUT/"preregistered_merge_scope.json"
    if lock.exists() and read(lock)!=rule:
        raise ValueError("Locked natural paired-merge protocol changed")
    if not lock.exists():
        save(lock,rule)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fresh","freeze","strict","utility"))
    action=parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    with patch.object(trial,"anchor",trial.qualified,create=True):
        if action=="fresh":
            with patch.multiple(fresh,experiment=trial,REPORT=REPORT,OUT=OUT,DEVICE=trial.DEVICE,
                                SALT="qwen15b-ffn96-matched-merge-independent-v1",collect_rule=register):
                fresh.screen("run")
        else:
            with patch.multiple(formal,trial=trial,REPORT=REPORT,OUT=STRICT):
                with patch.multiple(formal.gates.evaluator,ARM=trial.ARM,FOUR=trial.qualified.REPORT,REPORT=REPORT,OUT=STRICT,
                                    BASE=BASE,prepare=formal.prepare,native=formal.model):
                    formal.gates.evaluator.run(SimpleNamespace(action={"strict":"run"}.get(action,action),
                                                                 work=trial.WORK,report=REPORT,device=trial.DEVICE))
