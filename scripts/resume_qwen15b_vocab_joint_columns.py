"""Provide the missing tensor writer and replay the identical joint FIT construction."""

from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import export_qwen15b_vocab_joint_columns as trial
from drydistill.eval_data import sha256
from drydistill.eval_run import save


def run():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    plan,training=trial.freeze()
    lock=trial.REPORT/"plan.json"
    if trial.read(lock)!=plan or (trial.REPORT/"construction.json").exists():
        raise ValueError("The registered incomplete construction must be reused")
    save(trial.REPORT/"tensor_writer_replay.json",{
        "preregistered_plan_sha256":sha256(lock),"recovery_source_sha256":sha256(Path(__file__)),
        "reason":"Install the missing save_file binding and serialize strided solve tensors contiguously without changing any value. "
                 "This retry precedes every independent probe and held-out score. Axes, FIT documents, "
                 "signed losses, covariance, solver and BF16 reconstruction all use the unchanged program."
    })
    def write_contiguous(tensors, filename, **kwargs):
        save_file({k: value.contiguous() for k, value in tensors.items()}, filename, **kwargs)

    with (patch.object(trial,"save_file",write_contiguous,create=True),
          patch.multiple(trial.shared,REPORT=trial.REPORT,WORK=trial.WORK,ARM=trial.ARM,DEVICE=trial.DEVICE,
                         survey=lambda _:trial.full_survey(plan,training),save_file=write_contiguous)):
        trial.shared.construct(plan)


if __name__=="__main__":
    run()
