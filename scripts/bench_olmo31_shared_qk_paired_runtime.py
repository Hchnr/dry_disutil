"""Validate bitwise and benchmark paired shared-residual Q/K inference."""

import argparse
import fcntl
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill import olmo_shared_qk_inference as pairing
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import bench_olmo31_action_decode_pairs as prior
from scripts import bench_olmo31_shared_qk_residual as legacy
from scripts.ifeval_run import sha, verify

native, factor = legacy.native, legacy.factor
REPORT = factor.REPORT / "paired_native_b1"
LOCK, RESULT = (REPORT / f"{x}.json" for x in ("protocol", "timing"))
ACTION, REFERENCE, PAIRED = ("action", "factor_native", "factor_paired")
ARMS = (ACTION, REFERENCE, PAIRED)
READ, WRITE = legacy.READ, legacy.WRITE


def freeze(gpu):
    data = READ(native.LOCK)
    legacy_report = legacy.REPORT / "timing.json"
    verify(legacy.LOCK, READ(legacy_report)["protocol_sha256"])
    candidate = READ(factor.RECEIPT)
    verify(factor.LOCK, candidate["protocol_sha256"])
    specs = {ACTION: data["models"]["action_5098"], REFERENCE: candidate["models"][factor.ROLE]}
    plan = data | {
        "models": specs, "device": gpu, "roles": list(ARMS),
        "pins": {str(p): sha(p) for p in (
            Path(__file__), Path(pairing.__file__), Path(legacy.__file__),
            Path(native.__file__), Path(prior.__file__), Path(prior.slot.__file__),
            native.LOCK, legacy_report, legacy.LOCK, factor.LOCK, factor.RECEIPT,
        )},
        "scope": "Same physical factor and exact original BF16 matrices. Compare native and paired "
                 "prefill/graph-decode on the four prior frozen requests. Verify full BF16 logits, "
                 "token IDs and all valid K/V bitwise. Include the unmodified physical action arm "
                 "as a same-device speed reference. No change in weight or graph output semantics.",
    }
    WRITE(LOCK, plan)
    return plan


def summarize(plan, observations):
    rng = np.random.default_rng(plan["paired_seed"])
    n = plan["rounds"]
    draws = rng.integers(n, size=(30000, n))
    out = {}
    for mode, cases in observations.items():
        out[mode] = {}
        for name, records in cases.items():
            metrics = {}
            for metric in ("ttft_ms", "tpot_ms", "request_ms", "request_incremental_peak_bytes"):
                base = {r: np.array([row[r][metric] for row in records]) for r in ARMS}
                measures = {"median": {r: float(np.median(a)) for r, a in base.items()}}
                if metric.endswith("_ms"):
                    for earlier in (ACTION, REFERENCE):
                        ratio = 100 * (base[PAIRED] / base[earlier] - 1)
                        measures[f"paired_vs_{earlier}"] = {
                            "median_delta_pct": float(np.median(ratio)),
                            "ci95_pct": np.quantile(np.median(ratio[draws], axis=1), [.025, .975]).tolist(),
                        }
                metrics[metric] = measures
            out[mode][name] = metrics
    return out


@torch.inference_mode()
def measure(plan):
    gpu = plan["device"]
    device = torch.device(f"cuda:{gpu}")
    lease = native.ARTIFACT.native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        native.verified_receipts(plan)
        initial = native.hardware.gpu_snapshot(device)
        compression = native.replay.build.prior.compression_nll
        with patch.object(compression, "load_checkpoint", load_shared_qk_residual):
            reference, mem_ref = native.load(plan, REFERENCE, device)
        action, mem_action = native.load(plan, ACTION, device)
        engine = pairing.SharedResidualInference(reference.model)
        watch = prior.CaptureWatches(pairing._finish_pair)
        with patch.object(pairing, "_finish_pair", watch), engine.active(), decoder_layer_rope():
            paired = FixedShapeDecoder(reference.model, **plan["execution"])
        expected_launches = len(engine.pairs) * 4
        if watch.calls != expected_launches:
            raise ValueError(f"Found {watch.calls} of {expected_launches} intended capture launches")
        paired.graph = native.replay.ReplayCounter(paired.graph)
        devices = {ACTION: action, REFERENCE: reference, PAIRED: paired}
        verification, observations = {}, {}
        for mode in native.MODES:
            verification[mode] = {}
            observations[mode] = {}
            for name, case in plan["cases"].items():
                proof = prior.slot.trace(reference, case, mode)
                prefill_watch = prior.CaptureWatches(pairing._finish_pair)
                with patch.object(pairing, "_finish_pair", prefill_watch), engine.active():
                    verified = prior.slot.trace(paired, case, mode, before=proof)
                if prefill_watch.calls != len(engine.pairs):
                    raise ValueError("Prefill did not execute each qualified paired layer")
                ref_ids = proof["ids"]
                verification[mode][name] = {
                    "factor_logits_bitwise": verified["logits"].numel(),
                    "factor_prefill_kv_bitwise": verified["prefill"],
                    "factor_final_kv_bitwise": verified["final"],
                    "factor_generated_tokens": len(ref_ids),
                    "prefill_paired_launches": prefill_watch.calls,
                }
                del proof, verified
                expected = {ACTION: native.trace(action, case, mode)[0], REFERENCE: ref_ids, PAIRED: ref_ids}
                records = []
                for rep in range(plan["rounds"]):
                    turn = rep % len(ARMS)
                    order = ARMS[turn:] + ARMS[:turn]
                    out = {}
                    for r in order:
                        with engine.active() if r == PAIRED else nullcontext():
                            out[r] = native.timed(devices[r], case, mode)
                        if out[r]["ids"] != expected[r]:
                            raise ValueError(f"Timed replay no longer matches exact reference {r}/{mode}/{name}")
                    records.append(out)
                observations[mode][name] = records
                print(mode, name, verification[mode][name],
                      {r: round(float(np.median([a[r]["request_ms"] for a in records])), 3) for r in ARMS},
                      flush=True)
        result = {
            "protocol_sha256": sha(LOCK), "verification": verification, "raw": observations,
            "summary": summarize(plan, observations),
            "permanent_extra_bytes": engine.resident_extra_bytes,
            "capture_paired_launches": watch.calls,
            "cold_reference_memory": {ACTION: mem_action, REFERENCE: mem_ref},
            "gpu_before": initial, "gpu_after": native.hardware.gpu_snapshot(device),
        }
        WRITE(RESULT, result)
        print(RESULT, sha(RESULT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    measure(freeze(args.gpu))
