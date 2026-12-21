"""Load identical native BF16 weights outside inference mode for registered FIT VJPs."""

from pathlib import Path
from unittest.mock import patch

import torch

import score_qwen15b_ffn_matched_merges as trial
from drydistill.eval_data import sha256
from drydistill.eval_run import save


def qualified_without_inference(device):
    loader=trial.depth.prior.capacity
    with patch.object(loader,"REPORT",trial.qualified.base.REPORT):
        model=loader.load_native.__wrapped__(device)
    return trial.attach_input_complement(model)


def run():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    plan,training=trial.freeze()
    lock=trial.REPORT/"plan.json"
    if trial.read(lock)!=plan or (trial.REPORT/"static_rank_transfer.json").exists():
        raise ValueError("The same registered unfinished merge selection must be replayed")
    save(trial.REPORT/"autograd_loader_replay.json",{"frozen_plan_sha256":sha256(lock),
         "wrapper_source_sha256":sha256(Path(__file__)),
         "scope":"Load the identical source weights outside torch inference_mode so autograd can save native tensors "
                 "for FIT vector–Jacobian products. Use the same staged vocabulary, output head and input complement. "
                 "The initial process stopped before any FIT gradient was recorded. No data, rule, gate or precision changed."})
    with patch.object(trial.qualified,"native",qualified_without_inference):
        trial.construct(plan,training)


if __name__=="__main__":
    run()
