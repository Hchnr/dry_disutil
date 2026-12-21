"""Verify approximate K padding with strided restore against materialized cropping."""

import fcntl
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_padded_k_runtime as bench
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_padded_k import CompactOlmo3PaddedKPrefillPairs
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

dispatch, old = bench.isolated.dispatch, bench.old
ROOT = bench.ROOT / "stride_audit"
LOCK = ROOT / "protocol.json"


def freeze():
    plan = bench.freeze()
    payload = {"parent_sha256": sha256(bench.LOCK), "source_sha256": sha256(__file__),
               "device": 6, "cohort": "c4", "layers_zero_based": list(dispatch.profile.LAYERS),
               "scope": "Audit the full padded storage of all 32 layers and compare the strided padded "
                        "restoration against a contiguous crop on 3 frozen C4 states. This tests equality "
                        "between two approximate paths with the very same aligned GEMM, and checks "
                        "the no-extra-parameter claim. The original native GEMM is a distinct reference."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and old.prior.read(LOCK) != payload:
        raise ValueError("The padded K stride audit protocol changed")
    if not LOCK.exists():
        save(LOCK, payload)
    return plan, payload


@torch.inference_mode()
def run(plan, audit):
    out = ROOT / "result.json"
    index = audit["device"]
    lock = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lock.open("r+") as lease, patch.object(old, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            raise FileExistsError(out)
        before = old.snapshot()
        if before["memory.free"] < 20 * 1024 or before["name"] != "NVIDIA H100 80GB HBM3":
            raise RuntimeError("Expected matching H100 with sufficient free memory")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        model_role = old.ROLES[1]
        w = bench.current.Weight(model_role, plan["models"][model_role], device)
        initial_params = sum(p.numel() for p in w.model.parameters())
        plain = CompactOlmo3RMSScalarWritePairs(w.model)
        padded = CompactOlmo3PaddedKPrefillPairs(w.model)
        inputs, _ = bench.current.tensor_inputs(plan["cases"][audit["cohort"]], 2, device)
        with olmo_layer_rope(w.model):
            hidden = dispatch.profile.hidden_states(dispatch.WeightScope(w, plain), inputs)
        storage = []
        for layer, pair in enumerate(padded.pairs):
            logical = pair.weights[1]
            actual = pair.padded_k
            storage.append({"layer_one_based": layer + 1, "logical_rows": logical.shape[0],
                            "physical_rows": actual.shape[0], "source_diff_bf16": dispatch.profile.bitwise(
                                logical, actual[:logical.shape[0]]),
                            "added_nonzero_values": int(actual[logical.shape[0]:].count_nonzero()),
                            "no_out_of_bounds_keep": int(pair.inverse[1].max()) < pair.active[1],
                            "repair_contained": pair.active[1] + pair.ranks[1] == logical.shape[0]})
        checks = []
        for layer, h in hidden.items():
            q, k = bench.isolated.normalized_with_k(plain.pairs[layer], h, padded.pairs[layer].padded_k)
            q2, k2 = padded.pairs[layer].normalized(h)
            checks.append({"layer_one_based": layer + 1, "q_bf16_diff": dispatch.profile.bitwise(q, q2),
                           "k_bf16_diff": dispatch.profile.bitwise(k, k2)})
        final_params = sum(p.numel() for p in w.model.parameters())
        exact = (all(row["q_bf16_diff"] == row["k_bf16_diff"] == 0 for row in checks)
                 and all(not row["source_diff_bf16"] and not row["added_nonzero_values"]
                         and row["no_out_of_bounds_keep"] and row["repair_contained"] for row in storage)
                 and initial_params == final_params == plan["models"][model_role]["params"])
        result = {"protocol_sha256": sha256(LOCK), "baseline_parameters": initial_params,
                  "approximate_runtime_parameters": final_params, "runtime_buffers": padded.allocation(),
                  "storage": storage, "projection": checks, "strided_equals_crop": exact, "gpu_before": before}
        save(out, result)
        print("strided aligns with materialized crop", exact, checks, flush=True)


if __name__ == "__main__":
    plan, audit = freeze()
    print("audit", sha256(LOCK), flush=True)
    run(plan, audit)
