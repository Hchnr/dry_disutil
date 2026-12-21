"""Compare fused Q/K row restoration at the native, two-device 32B prefill entry."""

import argparse
import fcntl
import json
import os
from contextlib import ExitStack, nullcontext
from itertools import permutations
from pathlib import Path
from statistics import median

import bench_olmo32b_quartet_resident as resident
import export_olmo32b_quartet_standalone as release
import numpy as np
import torch
from verify_olmo32b_serial_prefill import exact, native_request

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

REPORT = resident.REPORT / "prefill_restore"
ROLES = ("native_a", "native_b", "fused_rows")
STEPS = 6


def freeze(devices):
    source = resident.REPORT / "protocol.json"
    inputs = json.loads(source.read_text())
    plan = {
        "input_protocol_sha256": sha256(source),
        "standalone_sha256": sha256(release.DEFAULT_PACKAGE / "standalone.json"),
        "source_hashes": {str(path): sha256(path) for path in (Path(__file__),
                          Path(native_request.__code__.co_filename),
                          Path("src/drydistill/compact_projection_prefill.py"))},
        "placement": [str(device) for device in devices], "split_after_layer": 32,
        "cases": [{key: case[key] for key in ("name", "documents", "length")} for case in inputs["requests"]],
        "roles": ROLES, "exact_generated_steps": STEPS, "measured_orders": list(permutations(ROLES)) * 2,
        "scope": "Native compact checkpoint for all arms; same GEMM, BF16 and SDPA. Only multi-token "
                 "Q/K restoration and static diagonal weight square caching change. Require all logits, actual "
                 "greedy IDs, and effective cache parity through six real native steps; TTFT ends at host delivery.",
        "gates": "Native A/A bootstrap CI must lie within ±5%; fused vs mean of native arms must have "
                 "upper bootstrap CI below zero to claim a first-token saving.",
    }
    REPORT.mkdir(exist_ok=True)
    if (REPORT / "protocol.json").exists():
        raise FileExistsError(REPORT / "protocol.json")
    save(REPORT / "protocol.json", plan)
    return plan, inputs["requests"]


@torch.inference_mode()
def run(devices):
    plan, cases = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, [str(device) for device in devices], split_at=32)
    before = resident.resident(devices)
    rows = CompactPrefillRows(model)
    resident.synchronize(devices)
    after = resident.resident(devices)
    result = {"protocol_sha256": sha256(REPORT / "protocol.json"), "pairs": len(rows.pairs),
              "live_extra_bytes": [a - b for b, a in zip(before, after, strict=True)], "cases": {}}
    if len(rows.pairs) != 64:
        raise ValueError("Expected all 64 layer Q/K pairs in the actual standalone checkpoint")
    rng = np.random.default_rng(20261220)
    with olmo_layer_rope(model):
        for case in cases:
            name = case["name"]
            prompt = torch.tensor(case["ids"], device=devices[0])
            base = native_request(model, prompt, None, None, False, STEPS, devices)
            with rows.active():
                fused = native_request(model, prompt, None, None, False, STEPS, devices)
            correct = exact(base, fused)
            del base, fused
            save(REPORT / f"{name}_exactness.json", correct)
            print("Fused 32B prefill exact", name, correct["bitwise_full_logit_values"], flush=True)
            rounds = []
            for i, order in enumerate((ROLES, ROLES[::-1], *plan["measured_orders"])):
                measurements = {}
                for arm in order:
                    with rows.active() if arm == "fused_rows" else nullcontext():
                        elapsed, ids, _, _ = native_request(model, prompt, None, None, False, 1, devices)
                    if ids[0] != correct["actual_ids"][0]:
                        raise ValueError("Timing lost its audited first word")
                    measurements[arm] = elapsed
                if i >= 2:
                    rounds.append({"order": order, "ttft_ms": measurements})
                    save(REPORT / f"{name}_rounds.json", rounds)
            raw = [row["ttft_ms"] for row in rounds]
            aa = resident.bootstrap_percent([100 * (x["native_a"] / x["native_b"] - 1) for x in raw], rng, 10_000)
            effect = resident.bootstrap_percent(
                [100 * (x["fused_rows"] / ((x["native_a"] + x["native_b"]) / 2) - 1) for x in raw], rng, 10_000)
            qualified = max(abs(limit) for limit in aa["ci95_pct"]) <= 5
            statistics = {"native_AA": aa, "native_comparison_qualified": qualified,
                          "fused_vs_native": effect, "speed_confirmed": qualified and effect["ci95_pct"][1] < 0,
                          "median_ms": {role: median(row[role] for row in raw) for role in ROLES}}
            result["cases"][name] = statistics
            save(REPORT / "result.json", result)
            print("Fused 32B prefill timing", name, statistics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2 or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use two distinct CUDA devices and set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lease = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{index}") for index in args.devices])
