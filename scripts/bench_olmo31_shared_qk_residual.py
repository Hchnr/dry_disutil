"""Counterbalance native B1 latency of the action and shared-factor checkpoints."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import bench_olmo31_action_tail5098_native as native
from scripts import export_olmo31_shared_qk_residual as factor
from scripts.ifeval_run import sha, verify

REPORT = factor.REPORT / "native_b1"
LOCK = REPORT / "protocol.json"
ACT, FACT = "action_5098", "shared_factor"
ROLES = (ACT, FACT)
READ, WRITE = factor.READ, factor.WRITE


def freeze(gpu):
    parent = READ(native.LOCK)
    factors = READ(factor.RECEIPT)
    verify(factor.LOCK, factors["protocol_sha256"])
    models = {ACT: parent["models"][ACT], FACT: factors["models"][factor.ROLE]}
    plan = parent | {
        "models": models, "device": gpu, "roles": list(ROLES),
        "pins": {str(p): sha(p) for p in (Path(__file__), Path(native.__file__), native.LOCK,
                                          factor.LOCK, factor.RECEIPT)},
        "scope": "Same-device counterbalanced B1 warm requests on the same four frozen original texts. "
                 "Verify original full BF16 head, forced-decode graph parity and native eager outputs "
                 "within each model. Compare actual time with a common 16-step fixed continuation, "
                 "and separately in ordinary greedy generation. Latest CUDA graphs for both checkpoints.",
    }
    WRITE(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan):
    gpu = plan["device"]
    device = torch.device(f"cuda:{gpu}")
    lease = native.ARTIFACT.native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        initial = native.hardware.gpu_snapshot(device)
        native.verified_receipts(plan)
        decoders, mem, equality = {}, {}, {}
        compression = native.replay.build.prior.compression_nll
        with patch.object(compression, "load_checkpoint", load_shared_qk_residual):
            decoders[FACT], mem[FACT] = native.load(plan, FACT, device)
        decoders[ACT], mem[ACT] = native.load(plan, ACT, device)
        for role in ROLES:
            equality[role] = {k: native.check(decoders[role], case) for k, case in plan["cases"].items()}
        raw, summary = {}, {}
        seed = np.random.default_rng(plan["paired_seed"])
        for mode in native.MODES:
            raw[mode], summary[mode] = {}, {}
            for name, case in plan["cases"].items():
                records = []
                for r in range(plan["rounds"]):
                    order = ROLES if r % 2 == 0 else ROLES[::-1]
                    record = {key: native.timed(decoders[key], case, mode) for key in order}
                    for key in order:
                        expected = equality[key][name]["same_weight_graph_vs_direct_flash"][mode]["ids"]
                        if record[key]["ids"] != expected:
                            raise ValueError("Timed replay changed the verified native token sequence")
                    records.append(record)
                raw[mode][name] = records
                boot = seed.integers(len(records), size=(30000, len(records)))
                fields = ("ttft_ms", "tpot_ms", "request_ms")
                summary[mode][name] = {}
                for field in fields:
                    a, b = (np.array([r[k][field] for r in records]) for k in ROLES)
                    relative = 100 * (b / a - 1)
                    summary[mode][name][field] = {
                        "median_action": float(np.median(a)), "median_factor": float(np.median(b)),
                        "median_factor_delta_pct": float(np.median(relative)),
                        "paired95_pct": np.quantile(np.median(relative[boot], axis=1), [.025, .975]).tolist(),
                    }
                print(mode, name, summary[mode][name]["request_ms"], flush=True)
        WRITE(REPORT / "timing.json", {
            "protocol_sha256": sha(LOCK), "summary": summary, "model_memory": mem, "raw": raw,
            "verification": equality, "gpu_before": initial, "gpu_after": native.hardware.gpu_snapshot(device),
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(freeze(args.gpu))
