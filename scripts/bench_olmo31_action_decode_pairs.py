"""Measure exact paired Q/K decode restoration on one fixed native Action checkpoint."""

import argparse
import fcntl
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

from drydistill import compact_decode_fusion as fusion
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import bench_olmo31_action_slot_projection as slot
from scripts.ifeval_run import sha, verify, write_json

native = slot.native
REPORT = native.REPORT / "exact_decode_pairs"
LOCK, RESULT = (REPORT / f"{n}.json" for n in ("protocol", "timing"))
READ = native.READ
ROLE = "action_5098"
ROUNDS = 8


class CaptureWatches:
    def __init__(self, kernel):
        self.kernel = kernel
        self.calls = 0

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def invoke(*args, **kwargs):
            self.calls += 1
            return launch(*args, **kwargs)

        return invoke


def freeze():
    source = native.freeze()
    slot_protocol, _ = slot.freeze()
    registry = READ(slot.QUAL)
    verify(slot.LOCK, registry["protocol_sha256"])
    if (
        tuple(registry["roles"][ROLE]["accepted_per_width"]) != ("256", "1152")
        or not registry["roles"][ROLE]["accepted_per_width"]["1152"]
    ):
        raise ValueError("Existing exact-slot long registration is missing")
    paths = (
        Path(__file__),
        Path(slot.__file__),
        Path(native.__file__),
        native.LOCK,
        slot.LOCK,
        slot.QUAL,
        slot.BINARY,
        Path("src/drydistill/compact_decode_fusion.py"),
        Path("src/drydistill/query_compact.py"),
        Path("src/drydistill/olmo_fixed_shape_decode.py"),
    )
    fixed = {
        "pins": {str(p): sha(p) for p in paths},
        "role": ROLE,
        "existing_native_model": source["models"][ROLE],
        "native_cases": list(source["cases"]),
        "rounds_per_mode": ROUNDS,
        "native_fixed_steps": native.STEPS,
        "shape": native.SHAPE,
        "short_arms": ["native", "paired_decode"],
        "long_arms": ["native", "paired_decode", "slot_prefill", "joint"],
        "scope": (
            "Share the same physical Action weights and capture two fixed B1 decode graphs, one native "
            "and one reusing CompactDecodePairs. Keep original GEMVs and exact restoring maps. Only long "
            "also tests the already qualified projection-dispatch prefill toggle. Check full-vocabulary "
            "logits, generated IDs, and every valid prefill/final K/V element bitwise on each same-model "
            "path before timing. All measurements share one H100 and one frozen prior four-request workload."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        if READ(LOCK) != fixed:
            raise ValueError("The immutable decoder experiment changed")
    else:
        write_json(LOCK, fixed)
    return source, registry["roles"][ROLE], slot_protocol


def grammar(record):
    rng = np.random.default_rng(20261222)
    common = rng.integers(ROUNDS, size=(10000, ROUNDS))
    fields = (
        "ttft_ms",
        "tpot_ms",
        "request_ms",
        "request_tokens_per_second",
        "request_incremental_peak_bytes",
    )
    result = {}
    for mode, cases in record.items():
        result[mode] = {}
        for name, rows in cases.items():
            arms = tuple(rows[0])
            centers = {
                role: {metric: float(median(x[role][metric] for x in rows)) for metric in fields}
                for role in arms
            }
            effects = {}
            for a, b in (
                ("paired_decode", "native"),
                ("slot_prefill", "native"),
                ("joint", "native"),
                ("joint", "slot_prefill"),
            ):
                if a not in centers or b not in centers:
                    continue
                effects[a + "_vs_" + b] = {}
                for field in fields[:-1]:
                    aa, bb = (np.asarray([r[k][field] for r in rows]) for k in (a, b))
                    draw = 100 * (np.median(aa[common], axis=1) / np.median(bb[common], axis=1) - 1)
                    effects[a + "_vs_" + b][field] = {
                        "delta_pct": 100 * (centers[a][field] / centers[b][field] - 1),
                        "paired_ci95_pct": np.quantile(draw, (0.025, 0.975)).tolist(),
                    }
            result[mode][name] = {"medians": centers, "paired": effects}
    return result


@torch.inference_mode()
def run(plan, qualified):
    device = torch.device("cuda:7")
    native.verified_receipts(plan | {"models": {ROLE: plan["models"][ROLE]}})
    result = {
        "protocol_sha256": sha(LOCK),
        "verification": {},
        "timing": {},
        "gpu_start": native.hardware.gpu_snapshot(device),
    }
    plain, memory = native.load(plan, ROLE, device)
    state = plain.model
    try:
        fused = fusion.CompactDecodePairs(state)
        watch = CaptureWatches(fusion._restore_pair)
        with patch.object(fusion, "_restore_pair", watch), fused.active(), decoder_layer_rope():
            paired = FixedShapeDecoder(state, **plan["execution"])
        if watch.calls != 4 * state.config.num_hidden_layers:
            raise ValueError(
                f"Paired kernel did not execute in every intended graph-capture layer: {watch.calls}"
            )
    except (RuntimeError, TypeError, ValueError) as err:
        result.update(
            status="stopped_before_timing",
            stage="graph_capture",
            blocker={"type": type(err).__name__, "detail": str(err)},
        )
        write_json(RESULT, result)
        print(result["blocker"], flush=True)
        return
    paired.graph = native.replay.ReplayCounter(paired.graph)
    slot_arm = slot.install(plain, qualified)
    result.update(
        memory=memory,
        paired_decode_extra_bytes=fused.resident_extra_bytes,
        slot_workspace_bytes=slot_arm[-1],
        paired_capture_layer_launches=watch.calls,
    )
    active = {
        "native": (plain, False),
        "paired_decode": (paired, False),
        "slot_prefill": (plain, True),
        "joint": (paired, True),
    }

    for mode in native.MODES:
        result["verification"][mode] = {}
        for key, case in plan["cases"].items():
            candidates = tuple(active) if len(case["prompt"]) > 256 else ("native", "paired_decode")
            reference = slot.trace(plain, case, mode)
            checked = {"native_ids": reference["ids"]}
            for name in candidates[1:]:
                decoder, prefill = active[name]
                try:
                    with slot.optimized(decoder, slot_arm) if prefill else nullcontext():
                        output = slot.trace(decoder, case, mode, before=reference)
                except (RuntimeError, TypeError, ValueError) as err:
                    result.update(
                        status="stopped_before_timing",
                        stage="full_positions_exactness",
                        case=key,
                        mode=mode,
                        failed_arm=name,
                        blocker={"type": type(err).__name__, "detail": str(err)},
                    )
                    write_json(RESULT, result)
                    print(result["stage"], key, mode, name, result["blocker"], flush=True)
                    return
                checked[name] = {
                    "full_logits_bitwise_bf16_elements": output["logits"].numel(),
                    "generated_ids_exact": len(output["ids"]),
                    "prefill_valid_kv_elements_equal": output["prefill"],
                    "final_valid_kv_elements_equal": output["final"],
                }
            del reference
            result["verification"][mode][key] = checked
            print("Paired decode bitwise validation", mode, key, list(checked), flush=True)
    write_json(RESULT, result)

    for mode in native.MODES:
        result["timing"][mode] = {}
        for key, case in plan["cases"].items():
            roles = tuple(active) if len(case["prompt"]) > 256 else ("native", "paired_decode")
            rows = []
            for n in range(ROUNDS):
                i = n % len(roles)
                order = roles[i:] + roles[:i]
                row = {}
                for role in order:
                    decoder, prefill = active[role]
                    with slot.optimized(decoder, slot_arm) if prefill else nullcontext():
                        values = native.timed(decoder, case, mode)
                    if values["ids"] != result["verification"][mode][key]["native_ids"]:
                        raise ValueError("Timed trajectory no longer matches its parity proof")
                    row[role] = values
                rows.append(row)
            result["timing"][mode][key] = rows
            print(
                "Paired decode timed",
                mode,
                key,
                {r: round(median(row[r]["tpot_ms"] for row in rows), 3) for r in roles},
                flush=True,
            )
            write_json(RESULT, result)
    result.update(
        status="complete_bitwise_and_timed",
        summary=grammar(result["timing"]),
        gpu_end=native.hardware.gpu_snapshot(device),
    )
    write_json(RESULT, result)
    print(RESULT, sha(RESULT), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    plan, accepted, _ = freeze()
    print(LOCK, sha(LOCK), flush=True)
    dev = torch.device("cuda:7")
    lease = native.ARTIFACT.native.native.official.linear.WORK.parent / "cuda7.lease"
    with lease.open("a") as device:
        fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(dev)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        run(plan, accepted)
