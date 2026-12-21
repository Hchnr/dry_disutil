"""Repeat registered Qwen requests under the explicit deterministic CUDA policy."""

import argparse
import os
from pathlib import Path

import torch
from bench_qwen15b_vocab_runtime import REPORT, plan, run
from score_qwen15b_tied_tail import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT / "deterministic")
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    args = parser.parse_args()
    preregistered, sequences = plan(args)
    if preregistered != read(REPORT / "protocol.json"):
        raise ValueError("The independent replay must retain the original input and request settings")
    added = {"deterministic_algorithms": True, "cublas_workspace_config": ":4096:8",
             "first_attempt_protocol_sha256": sha256(REPORT / "protocol.json"),
             "first_attempt_partial_result_sha256": sha256(REPORT / "results.json"), "wrapper_sha256": sha256(__file__)}
    frozen = {**preregistered, "deterministic_replay": added}
    lock = args.report / "protocol.json"
    if lock.exists() and read(lock) != frozen:
        raise ValueError("The registered deterministic comparison changed")
    if args.action == "freeze" and not lock.exists():
        args.report.mkdir(exist_ok=True)
        save(lock, frozen)
    if args.action == "run":
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != added["cublas_workspace_config"] or not lock.exists():
            raise ValueError("Set the registered cuBLAS workspace before running the frozen comparison")
        if (args.report / "results.json").exists():
            raise ValueError("The deterministic comparison needs a fresh result")
        torch.use_deterministic_algorithms(True)
        run(args, frozen, sequences)
