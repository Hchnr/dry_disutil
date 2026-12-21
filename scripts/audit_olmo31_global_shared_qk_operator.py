"""Compare global shared and independent factors under the same static rotary metric."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo31_independent_factor_qk_operator as paired
from scripts import export_olmo31_global_shared_qk as shared
from scripts.ifeval_run import sha, verify

REPORT = shared.REPORT / "operator_audit"
LOCK, RESULT = REPORT / "protocol.json", REPORT / "comparison.json"
READ, WRITE = paired.READ, paired.WRITE
PAIRED_LOCK = paired.LOCK


def freeze():
    previous = READ(PAIRED_LOCK)
    target = READ(shared.RECEIPT)
    verify(shared.LOCK, target["protocol_sha256"])
    model = target["models"][shared.ROLE]
    independent = previous["models"]["independent"]
    if independent["shards"][shared.local.MODEL] != model["shards"][shared.local.MODEL]:
        raise ValueError("Global factors do not have an identical compact BF16 base")
    plan = previous | {
        "pins": {str(p): sha(p) for p in (Path(__file__), Path(paired.__file__), PAIRED_LOCK,
                                          shared.LOCK, shared.RECEIPT)},
        "models": {"shared": model, "independent": independent},
        "role_note": "Shared denotes the global explicitly budgeted shared control, with the same base and "
                     "identical restored output slots as the global independent candidate.",
    }
    WRITE(LOCK, plan)
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads", type=int, default=8)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    with patch.multiple(paired, freeze=freeze, LOCK=LOCK, RESULT=RESULT, REPORT=REPORT):
        paired.run()
