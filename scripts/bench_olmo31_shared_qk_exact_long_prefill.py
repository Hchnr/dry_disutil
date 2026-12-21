"""Reuse already-qualified GEMMs on the bitwise-equal shared-factor base weights."""

import argparse
import fcntl
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from drydistill import olmo_shared_qk_inference as pairing
from drydistill.olmo3_slot_projection_dispatch import SlotProjectionDispatch
from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import bench_olmo31_shared_qk_ordered_decode as comparison
from scripts.ifeval_run import sha, verify

native, factor, pri = comparison.native, comparison.factor, comparison.pri
REPORT = factor.REPORT / "qualified_long_prefill"
LOCK, RESULT = (REPORT / f"{x}.json" for x in ("protocol", "timing"))
REF, NEW = "factor_paired", "factor_paired_registered_prefill"
READ, WRITE = comparison.READ, comparison.WRITE


def freeze(gpu):
    base = READ(native.LOCK)
    factors = READ(factor.RECEIPT)
    verify(factor.LOCK, factors["protocol_sha256"])
    registry = READ(pri.slot.QUAL)
    verify(pri.slot.LOCK, registry["protocol_sha256"])
    plan = base | {
        "device": gpu, "models": {"action": base["models"]["action_5098"], "factor": factors["models"][factor.ROLE]},
        "cases": {k: v for k, v in base["cases"].items() if len(v["prompt"]) == 1152},
        "pins": {str(f): sha(f) for f in (
            Path(__file__), Path(pairing.__file__), Path(comparison.__file__), native.LOCK, factor.LOCK,
            factor.RECEIPT, pri.slot.LOCK, pri.slot.QUAL, pri.slot.BINARY,
        )},
        "scope": "Transfer the already registered 1152-token exact Action projection kernels to the "
                 "same original Q/K matrix tensors inside the factor model, and verify whole trace "
                 "bitwise with the factor native paired references. Same H100 standalone requests.",
    }
    WRITE(LOCK, plan)
    return plan, registry["roles"]["action_5098"]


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
        native.verified_receipts(plan)
        initial = native.hardware.gpu_snapshot(device)
        action, _ = native.load(plan, "action", device)
        params = pri.slot.effective_weights(pri.slot.projections(action))
        _, action_dispatch, reserved = pri.slot.install(action, qualified)
        compression = native.replay.build.prior.compression_nll
        with patch.object(compression, "load_checkpoint", load_shared_qk_residual):
            original, _ = native.load(plan, "factor", device)
        engine = pairing.SharedResidualInference(original.model)
        mapping = {}
        matched_tensors = 0
        for (label, before), after in zip(params.items(), (w for p in engine.pairs for w in p.weights), strict=True):
            if before.shape != after.shape or not torch.equal(before.view(torch.int16), after.view(torch.int16)):
                raise ValueError(f"Original factor projection differs from its qualified Action matrix: {label}")
            registered = action_dispatch.phases.get((before.data_ptr(), 1152))
            if registered is not None:
                mapping[after.data_ptr(), 1152] = registered
            matched_tensors += 1
        if len(mapping) != qualified["accepted_per_width"]["1152"]:
            raise ValueError("The full original long dispatch registry was not transferred")
        dispatch = SlotProjectionDispatch(action_dispatch.kernel, mapping)
        with engine.active():
            paired = comparison.capture(original.model, plan["execution"])

        @contextmanager
        def mode(enabled):
            start = dispatch.used
            with engine.active(), (
                patch.object(pairing, "F", SimpleNamespace(linear=dispatch.linear)) if enabled else nullcontext()
            ):
                yield
            if dispatch.used - start != (len(mapping) if enabled else 0):
                raise ValueError("Timed prefill disagrees with registered dispatch coverage")

        proof, observations, summary = {}, {}, {}
        rng = np.random.default_rng(plan["paired_seed"])
        draws = rng.integers(plan["rounds"], size=(30000, plan["rounds"]))
        for kind in native.MODES:
            proof[kind], observations[kind], summary[kind] = {}, {}, {}
            for name, case in plan["cases"].items():
                with mode(False):
                    before = pri.slot.trace(paired, case, kind)
                with mode(True):
                    after = pri.slot.trace(paired, case, kind, before=before)
                expected = before["ids"]
                proof[kind][name] = {"logits": after["logits"].numel(), "tokens": len(expected),
                                     "prefill_kv": after["prefill"], "final_kv": after["final"]}
                del after, before
                reps = []
                for i in range(plan["rounds"]):
                    record = {}
                    for key in ((REF, NEW) if i % 2 == 0 else (NEW, REF)):
                        with mode(key == NEW):
                            record[key] = native.timed(paired, case, kind)
                        if record[key]["ids"] != expected:
                            raise ValueError("Timing did not preserve the exact factor trajectory")
                    reps.append(record)
                observations[kind][name] = reps
                measures = {}
                for field in ("ttft_ms", "tpot_ms", "request_ms"):
                    a, b = (np.asarray([rep[key][field] for rep in reps]) for key in (REF, NEW))
                    delta = 100 * (b / a - 1)
                    measures[field] = {
                        "paired": float(np.median(a)), "registered": float(np.median(b)),
                        "median_relative_change_pct": float(np.median(delta)),
                        "ci95_pct": np.quantile(np.median(delta[draws], axis=1), [.025, .975]).tolist(),
                    }
                print(kind, name, measures, flush=True)
                summary[kind][name] = measures
        WRITE(RESULT, {"protocol_sha256": sha(LOCK), "matched_weight_tensors": matched_tensors,
                       "per_prompt_dispatches": len(mapping), "shared_workspace_bytes": reserved,
                       "proof": proof, "timing": observations, "summary": summary, "gpu": initial})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(*freeze(args.gpu))
