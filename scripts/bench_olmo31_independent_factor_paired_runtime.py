"""Verify and benchmark the paired inference path on physical independent factor students."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from drydistill.olmo_layerwise_qk_inference import LayerwiseResidualInference
from scripts import bench_olmo31_shared_qk_paired_runtime as reused
from scripts import export_olmo31_global_independent_qk as independent
from scripts import export_olmo31_independent_ffn_frontier as frontier
from scripts.ifeval_run import sha, verify

MODELS = {
    "6477": (frontier.ROOT, frontier.LOCK, frontier.RECEIPT, frontier.SLICE),
    "5098": (independent.REPORT, independent.LOCK, independent.RECEIPT, independent.ROLE),
}


def freeze(benchmark, gpu):
    parent, source_lock, receipt, role = MODELS[benchmark]
    actual = reused.READ(receipt)
    verify(source_lock, actual["protocol_sha256"])
    before = reused.READ(reused.native.LOCK)
    model = actual["models"][role]
    report = parent / "paired_native_b1"
    lock = report / "protocol.json"
    paths = (
        Path(__file__), Path(reused.__file__), Path(reused.pairing.__file__),
        Path("src/drydistill/olmo_layerwise_qk_inference.py"), reused.native.LOCK, source_lock, receipt,
    )
    plan = before | {
        "pins": {str(p): sha(p) for p in paths},
        "models": {reused.ACTION: before["models"]["action_5098"], reused.REFERENCE: model},
        "device": gpu, "roles": list(reused.ARMS),
        "scope": "Compare the independent-factor BF16 checkpoint with itself using native versus paired slot "
                 "restoration. Keep both distinct factor GEMMs and full RMS denominators. Verify full logits, "
                 "valid KV and tokens bitwise, then measure original fixed prefill and B1 decode on one GPU.",
    }
    reused.WRITE(lock, plan)
    return plan, report, lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=MODELS)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings, report, lock = freeze(args.checkpoint, args.gpu)
    with (
        patch.multiple(reused, REPORT=report, LOCK=lock, RESULT=report / "timing.json",
                       load_shared_qk_residual=load_independent_qk_residual),
        patch.object(reused.pairing, "SharedResidualInference", LayerwiseResidualInference),
    ):
        reused.measure(settings)
