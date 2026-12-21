"""Replay qualified and deranged rank-128 heads at frozen PG-19 hidden states."""

import fcntl
from unittest.mock import patch

import torch

import diagnose_olmo32b_rank256_nll as decomposition
import olmo32b_rank128_c4_deranged as trial


if __name__ == "__main__":
    gpu = 7
    with (trial.base.ROOT.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        with patch.multiple(decomposition.trial, PARENT=trial.MATCHED, PARENT_REPORT=trial.MATCHED_REPORT,
                            OUT=trial.OUT, REPORT=trial.REPORT, ROLES=trial.ROLES):
            decomposition.run(device)
