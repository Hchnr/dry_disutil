"""Evaluate the exploratory regularized artifact with the original frozen scorer."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo3_shape_projected_readout as native
from scripts import olmo3_layout_regularized_readout as fit
from scripts import olmo3_shape_projected_readout as shape
from scripts.ifeval_run import sha, verify, write_json

LOCK = fit.REPORT / "cold_protocol.json"


def freeze():
    p = native.freeze()
    if LOCK.exists():
        lock = shape.READ(LOCK)
        for name, expected in lock["pins"].items():
            verify(Path(name), expected)
        return p
    model = shape.READ(fit.OUT)
    verify(fit.LOCK, model["protocol_sha256"])
    sources = (Path(__file__), Path(native.__file__), native.LOCK, fit.LOCK, fit.OUT)
    write_json(LOCK, {"pins": {str(x): sha(x) for x in sources}, "batches": [4, 8],
                     "scope": "Separately registered exploratory covariance penalty. It does not "
                              "replace the predeclared exact projection vs paired comparison."})
    return p


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, choices=(4, 8), required=True)
    cli.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    plan = freeze()
    model = shape.READ(fit.OUT)["model"]
    with patch.object(native, "checkpoint", lambda _: model):
        native.run(plan, fit.ROLE, args.batch, args.gpu)
