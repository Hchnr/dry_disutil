"""Bind the previously frozen FFN VJP helper to the GPU1 exchange worker."""

from pathlib import Path
from unittest.mock import patch

import torch

import score_qwen15b_value_ffn_capacity_exchange as experiment


INITIAL_PLAN = "5ca4db2f178be0545f7d6a180ee114b5012af456a6f9f141ce5ff5fce610a21f"


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if experiment.sha256(experiment.REPORT/"plan.json") != INITIAL_PLAN:
        raise ValueError("This technical restart requires the unchanged frozen original protocol")
    plan, original = experiment.freeze()
    if experiment.sha256(Path(experiment.__file__)) != plan["source_sha256"][str(Path(experiment.__file__))]:
        raise ValueError("The preregistered scoring and construction implementation changed")
    experiment.save(experiment.REPORT/"device_binding_recovery.json",
                    {"plan_sha256":INITIAL_PLAN,"old_helper_device":experiment.DEPTH.DEVICE,
                     "run_device":experiment.DEVICE,"scored_holdout_before_recovery":False,
                     "wrapper_sha256":experiment.sha256(Path(__file__))})
    with patch.object(experiment.DEPTH,"DEVICE",experiment.DEVICE):
        if not (experiment.REPORT/"static_rank_transfer.json").exists():
            experiment.run(plan,original)
