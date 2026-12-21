"""Reconstruct the same protected Gram control with a stable double eigensolver."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import fit_olmo31_math_margin_ffn as fit
from scripts import run_olmo31_math_margin_dense_suffix as dense
from scripts.ifeval_run import sha, verify, write_json

LOCK = dense.REPORT / "gram_recovery.json"


def robust_rotation(design, guard):
    wide = design.double()
    values, basis = torch.linalg.eigh(wide @ wide.T)
    root = basis * values.clamp_min(0).sqrt()
    generator = torch.Generator().manual_seed(20261219)
    noise = torch.randn(design.shape, generator=generator).to(design.device).double()
    protected = guard.double()
    projected = noise - (noise @ protected.T) @ protected
    frame, _ = torch.linalg.qr(projected.T, mode="reduced")
    refined = frame - protected.T @ (protected @ frame)
    frame, _ = torch.linalg.qr(refined, mode="reduced")
    return (root @ frame.T).to(design.dtype)


def freeze():
    dense.freeze()
    if LOCK.exists():
        p = dense.read(LOCK)
        for path, digest in p["files"].items():
            verify(Path(path), digest)
        return p
    sources = (Path(__file__), Path(fit.__file__), dense.LOCK, dense.REPORT / "fit_protocol.json")
    protocol = {"files": {str(path): sha(path) for path in sources},
                "trigger": "The original thin-SVD randomization exited at its fixed Gram residual gate. "
                           "No physical candidate, shadow pass or held-out scores were read. "
                           "Use a double symmetric square root of the same Gram and the same seeded "
                           "isotropic protected QR, leaving all evidence, doses and gates unchanged."}
    write_json(LOCK, protocol)
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    args = parser.parse_args()
    freeze()
    with patch.object(fit, "randomized_design", robust_rotation):
        dense.stage("fit", None, args.device)
