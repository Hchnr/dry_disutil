"""Verify and time exact ordered B1 reduction against paired, Action and dense paths."""

import argparse
import fcntl
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill import compact_decode_fusion, olmo_shared_qk_ordered_decode
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo_shared_qk_inference import SharedResidualInference
from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import bench_olmo31_shared_qk_paired_runtime as original
from scripts.ifeval_run import sha, verify

native, factor, pri = original.native, original.factor, original.prior
REPORT = factor.REPORT / "ordered_native_b1"
LOCK, RESULT = (REPORT / f"{name}.json" for name in ("protocol", "timing"))
READ, WRITE = original.READ, original.WRITE
DENSE, ACTION, PAIRED, ORDERED = "dense", "action_fast", "paired_factor", "ordered_factor"
ROLES = (DENSE, ACTION, PAIRED, ORDERED)


def freeze(gpu):
    primary = READ(native.LOCK)
    previous = READ(original.RESULT)
    verify(original.LOCK, previous["protocol_sha256"])
    action_qualification = READ(pri.slot.QUAL)
    verify(pri.slot.LOCK, action_qualification["protocol_sha256"])
    factors = READ(factor.RECEIPT)
    verify(factor.LOCK, factors["protocol_sha256"])
    plan = primary | {
        "models": {"dense": primary["models"]["dense"], "action": primary["models"]["action_5098"],
                   "factor": factors["models"][factor.ROLE]},
        "device": gpu, "roles": list(ROLES),
        "pins": {str(p): sha(p) for p in (
            Path(__file__), Path(olmo_shared_qk_ordered_decode.__file__),
            Path(compact_decode_fusion.__file__), Path(original.__file__), original.LOCK, original.RESULT,
            native.LOCK, pri.slot.LOCK, pri.slot.QUAL, pri.slot.BINARY, factor.LOCK, factor.RECEIPT,
        )},
        "scope": "Same GPU paired timings, four existing B1 fixed and greedy requests. Full factor native "
                 "BF16 logits and valid cache bytes verify paired and fused-order runtimes. Action uses "
                 "the previous exact paired CUDA decode and the separately qualified long-slot prefill "
                 "route on 1152 tokens only. Dense uses its frozen native request implementation.",
    }
    WRITE(LOCK, plan)
    return plan, action_qualification["roles"]["action_5098"]


def capture(net, spec):
    with decoder_layer_rope():
        new = FixedShapeDecoder(net, **spec)
    new.graph = native.replay.ReplayCounter(new.graph)
    return new


def effects(plan, measurements):
    rng = np.random.default_rng(plan["paired_seed"])
    n = plan["rounds"]
    draws = rng.integers(n, size=(30000, n))
    out = {}
    for mode, cases in measurements.items():
        out[mode] = {}
        for name, rounds in cases.items():
            calc = {}
            for field in ("ttft_ms", "tpot_ms", "request_ms", "request_incremental_peak_bytes"):
                arrays = {r: np.array([row[r][field] for row in rounds]) for r in ROLES}
                medians = {r: float(np.median(v)) for r, v in arrays.items()}
                item = {"median": medians}
                if field.endswith("_ms"):
                    for base in ROLES[:-1]:
                        delta = 100 * (arrays[ORDERED] / arrays[base] - 1)
                        item[f"ordered_vs_{base}"] = {
                            "median_delta_pct": float(np.median(delta)),
                            "ci95_pct": np.quantile(np.median(delta[draws], axis=1), [.025, .975]).tolist(),
                        }
                calc[field] = item
            out[mode][name] = calc
    return out


@torch.inference_mode()
def run(plan, qualified):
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

        dense, _ = native.load(plan, "dense", device)
        action, _ = native.load(plan, "action", device)
        action_runtime = compact_decode_fusion.CompactDecodePairs(action.model)
        with action_runtime.active():
            action_fast = capture(action.model, plan["execution"])
        action_slot = pri.slot.install(action, qualified)

        compression = native.replay.build.prior.compression_nll
        with patch.object(compression, "load_checkpoint", load_shared_qk_residual):
            factor_ref, _ = native.load(plan, "factor", device)
        engine = SharedResidualInference(factor_ref.model)
        ordered = olmo_shared_qk_ordered_decode.OrderedSharedResidualInference(factor_ref.model)
        with engine.active():
            factor_pair = capture(factor_ref.model, plan["execution"])
        watch = pri.CaptureWatches(olmo_shared_qk_ordered_decode._ordered_pair)
        with patch.object(olmo_shared_qk_ordered_decode, "_ordered_pair", watch), ordered.active():
            factor_ordered = capture(factor_ref.model, plan["execution"])
        if watch.calls != 4 * len(ordered.pairs):
            raise ValueError("Fused-order kernel did not run for every layer in the captured graph")
        decoders = {DENSE: dense, ACTION: action_fast, PAIRED: factor_pair, ORDERED: factor_ordered}

        @contextmanager
        def activate(role, case):
            if role in (PAIRED, ORDERED):
                with (engine if role == PAIRED else ordered).active():
                    yield
            elif role == ACTION and len(case["prompt"]) > 256:
                with pri.slot.optimized(action_fast, action_slot):
                    yield
            else:
                yield

        checks, timings = {}, {}
        for mode in native.MODES:
            checks[mode], timings[mode] = {}, {}
            for name, case in plan["cases"].items():
                verified, chosen = {}, {}
                for roles, ref in (((ACTION,), action), ((PAIRED, ORDERED), factor_ref)):
                    expected = pri.slot.trace(ref, case, mode)
                    for r in roles:
                        with activate(r, case):
                            out = pri.slot.trace(decoders[r], case, mode, before=expected)
                        chosen[r] = expected["ids"]
                        verified[r] = {"logits": out["logits"].numel(), "prefill_valid_kv": out["prefill"],
                                       "final_valid_kv": out["final"], "tokens": len(out["ids"])}
                    del expected, out
                chosen[DENSE] = native.trace(dense, case, mode)[0]
                checks[mode][name] = verified
                rounds = []
                for i in range(plan["rounds"]):
                    start = i % len(ROLES)
                    order = ROLES[start:] + ROLES[:start]
                    row = {}
                    for r in order:
                        with activate(r, case):
                            row[r] = native.timed(decoders[r], case, mode)
                        if row[r]["ids"] != chosen[r]:
                            raise ValueError(f"Timed run differs from verified path for {r}/{name}")
                    rounds.append(row)
                timings[mode][name] = rounds
                print(mode, name, {r: round(float(np.median([a[r]["request_ms"] for a in rounds])), 2)
                                   for r in ROLES}, flush=True)
        result = {
            "protocol_sha256": sha(LOCK), "bitwise": checks, "raw": timings, "summary": effects(plan, timings),
            "capture_ordered_launches": watch.calls, "factor_pair_metadata_bytes": ordered.resident_extra_bytes,
            "action_qualified_workspace_bytes": action_slot[-1],
            "gpu_before": initial, "gpu_after": native.hardware.gpu_snapshot(device),
        }
        WRITE(RESULT, result)
        print(RESULT, sha(RESULT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(*freeze(args.gpu))
