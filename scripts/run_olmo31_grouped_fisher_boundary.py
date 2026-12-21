"""Bind PyTorch's functional searchsorted for the already locked BF16 dose recovery."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import recover_olmo31_grouped_donor_fisher_dose as recovery
from scripts.ifeval_run import sha


def searchsorted(self, value, **kwargs):
    return torch.searchsorted(self, value, **kwargs)


def run(device):
    recovery.freeze()
    p = {"sources": {str(x): sha(x) for x in (Path(__file__), Path(recovery.__file__), recovery.LOCK)},
         "method": "The pinned Torch offers torch.searchsorted but no Tensor.searchsorted method. Bind the functional "
                   "form as a scoped process compatibility alias. Do not alter boundary samples, seed, data or any gate."}
    recovery.original.seal(recovery.ROOT / "torch_compatibility.json", p)
    with patch.object(torch.Tensor, "searchsorted", searchsorted, create=True):
        recovery.run(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    run(args.gpu)
