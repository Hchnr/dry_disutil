"""Use the already verified native decode buffers after a host loader exit."""

from pathlib import Path
from unittest.mock import patch

import torch

import bench_qwen15b_mixed_prefill_stream as benchmark
import score_qwen15b_ffn_cross_depth as archived
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import attach_input_complement, checkpoint_manifest


def run():
    plan = benchmark.freeze()
    exact = benchmark.release.REPORT / "exactness.json"
    certified = benchmark.read(exact)
    if not certified["passed"] or not all(certified["package_vs_quality_state"].values()):
        raise ValueError("CPU-loader recovery requires certified same-state release buffers")
    original = benchmark.read(archived.REPORT / "construction.json")
    pack = checkpoint_manifest(Path(plan["checkpoint"]))
    if pack["tensor_and_mapping_sha256"] != original["files"] or sha256(STATE) != original["original_staged_runtime_sha256"]:
        raise ValueError("The same-weight sidecar and staged native paths diverge")

    def materialize(path, device):
        if str(path) != plan["checkpoint"]:
            raise ValueError("The CPU-loader recovery substituted a different artifact")
        return attach_input_complement(archived.native(device))

    evidence = {"same_original_protocol_sha256": sha256(benchmark.REPORT / "protocol.json"),
                "verified_release_state": sha256(exact), "staged_tensor_sha256": sha256(STATE),
                "staged_initialization_receipt_sha256": sha256(RECEIPT),
                "recovery_script_sha256": sha256(Path(__file__)), "prior_ordinary_process_exit_code": 139,
                "scope": "Substitute the prior certified equal decoded state for the cold CPU decompression only. "
                         "Prefill, teacher, precision, greedy tokens, A/A orders, and benchmark boundaries are unchanged."}
    save(benchmark.REPORT / "load_recovery.json", evidence)
    with patch.object(benchmark, "load_qwen_input_complement", materialize):
        benchmark.run(plan)


if __name__ == "__main__":
    torch.set_num_threads(8)
    run()
