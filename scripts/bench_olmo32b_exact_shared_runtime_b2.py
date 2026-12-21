"""Confirm the frozen B2 request with the strided prefill readout left native."""

import argparse
import fcntl
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_exact_shared_runtime as original
import torch

REPORT = original.OUTPUT / "c4_b2_confirmation"
CASE = "c4_b2_1280"
ORIGINAL_COUNTS = original.counts_for


def freeze(out, devices):
    root = original.OUTPUT
    records = {name: original.base.read(root / name) for name in
               ("protocol.json", "coverage_failure.json", "parity.json", "result.json")}
    prior = records["protocol.json"]
    for path, digest in prior["source_sha256"].items():
        if original.shared.sha256(Path(path)) != digest:
            raise ValueError("Original frozen source changed")
    if set(records["parity.json"]) != {"pg19_b1_3584"} or set(records["result.json"]) != {"pg19_b1_3584"}:
        raise ValueError("Preserve the complete independent B1 arm and rerun the unscored B2 arm only")
    expected = ORIGINAL_COUNTS(2, "split_head")
    actual = (*expected[:-1], expected[-1] - 1)
    if records["coverage_failure.json"] != {"arm": "split_head", "actual": list(actual), "required": list(expected)}:
        raise ValueError("Expected one guarded native readout on the noncontiguous B2 prefill slice")
    files = [Path(__file__), *(root / file for file in records)]
    plan = {**prior, "devices": list(map(str, devices)), "cases": {CASE: prior["cases"][CASE]},
            "source_sha256": {**prior["source_sha256"], **{str(f): original.shared.sha256(f) for f in files}},
            "b2_dispatch": "The B2 prefill head receives a strided last-position view and uses native GEMM. "
                           "The optional readout graph covers all 23 eligible contiguous cached steps. "
                           "No weight, graph, case, timing order or numerical acceptance rule changes."}
    target = out / "protocol.json"
    if target.exists() and (original.base.read(target) != plan or (out / "outcome.json").exists()):
        raise ValueError("The separate B2 confirmation cannot overwrite a different or completed comparison")
    if not target.exists():
        original.shared.save(target, plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs=2, type=int, default=(5, 6))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.gpus[0] == args.gpus[1] or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use two distinct GPUs and CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(exist_ok=True, parents=True)
    def coverage(batch, arm):
        counts = ORIGINAL_COUNTS(batch, arm)
        return (*counts[:-1], counts[-1] - 1) if (batch, arm) == (2, "split_head") else counts

    with ExitStack() as scope:
        for gpu in sorted(args.gpus):
            lease = scope.enter_context((original.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scope.enter_context(patch.multiple(original, freeze=freeze, counts_for=coverage))
        original.run(args.output, [torch.device(f"cuda:{g}") for g in args.gpus])
