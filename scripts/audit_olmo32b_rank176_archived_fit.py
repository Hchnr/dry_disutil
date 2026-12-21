"""Verify the physical rank176 bisection against its original shared body."""

from unittest.mock import patch

import torch

import audit_olmo32b_rank192_archived_fit as audit
import olmo32b_rank176_archived_fit as trial


if __name__ == "__main__":
    torch.set_num_threads(5)
    with patch.multiple(audit.trial, REPORT=trial.REPORT, OUT=trial.OUT, RANK=trial.RANK,
                        TARGET=trial.TARGET, ROLES=trial.ROLES):
        audit.run()
