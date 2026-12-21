"""Integrate exact paired Q/K prefill and decode at the standalone 32B streaming entry."""

import argparse
import fcntl
import json
import os
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import monotonic

import bench_olmo32b_quartet_resident as resident
import export_olmo32b_quartet_standalone as release
import numpy as np
import torch

from drydistill.compact_pair_prefill import CompactPairPrefill
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

REPORT = resident.REPORT / "combined_qk_stream"
ARMS = ("native_a", "native_b", "decode_only", "prefill_and_decode")


def freeze(devices):
    original = resident.REPORT / "protocol.json"
    prefill = resident.REPORT / "prefill_restore/result.json"
    inputs = json.loads(original.read_text())
    if not json.loads(prefill.read_text())["cases"]["pg19_b1_4608"]["speed_confirmed"]:
        raise ValueError("Publish the independent bitwise prefill outcome before combining the runtime")
    plan = {
        "parent_inputs_sha256": sha256(original), "prefill_evidence_sha256": sha256(prefill),
        "checkpoint_sha256": sha256(release.DEFAULT_PACKAGE / "standalone.json"),
        "hashes": {str(path): sha256(path) for path in (Path(__file__), Path(resident.__file__),
                   Path("src/drydistill/compact_pair_prefill.py"),
                   Path("src/drydistill/compact_projection_prefill.py"),
                   Path("src/drydistill/compact_projection_pair_graph.py"))},
        "devices": [str(device) for device in devices], "seam_after_layer": 32,
        "cases": [{k: q[k] for k in ("name", "documents", "length")} for q in inputs["requests"]],
        "host_deliveries": resident.STEPS, "roles": ARMS,
        "orders": [[ARMS[i] for i in order] for order in resident.ORDERS] * 2,
        "scope": "Same released BF16 student, native SDPA and dynamic KV. In each request shape, verify all 24 "
                 "real generated logits, IDs and effective KV in the two optional routes before timing. "
                 "Native A/A interval must fit ±5% and candidate CI upper must be below zero for a speed claim.",
    }
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists():
        raise FileExistsError(lock)
    save(lock, plan)
    return plan, inputs["requests"]


@torch.inference_mode()
def run(devices):
    plan, cases = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, [str(d) for d in devices], split_at=32)
    rng = np.random.default_rng(20261220)
    results = {}
    with olmo_layer_rope(model):
        for request in cases:
            name = request["name"]
            prompt = torch.tensor(request["ids"], device=devices[0], dtype=torch.long)
            before = resident.resident(devices)
            began = monotonic()
            runtime = CompactPairPrefill(model, prompt.shape[0])
            resident.synchronize(devices)
            setup = {"setup_ms": 1000 * (monotonic() - began), "active_cuda_bytes":
                     [b - a for a, b in zip(before, resident.resident(devices), strict=True)]}
            native = resident.stream(model, prompt, devices, audit=True)
            gates = {}
            for arm in ARMS[2:]:
                before = runtime.decode.replays
                with runtime.active(restore=arm == "prefill_and_decode"):
                    candidate = resident.stream(model, prompt, devices, audit=True)
                gate = resident.check_exact(native, candidate)
                gate["candidate"] = gate.pop("cached")
                gate["decode_replays"] = runtime.decode.replays - before
                if gate["decode_replays"] != (resident.STEPS - 1) * len(model.model.layers):
                    raise ValueError("The combined scope did not exercise the actual decode graphs")
                gates[arm] = gate
                del candidate
            expected = native[0]["delivered"]
            del native
            save(REPORT / f"{name}_exactness.json", {"setup": setup, "gates": gates})
            print("32B combined Q/K bitwise", name, {arm: proof["bitwise_logits"] for arm, proof in gates.items()},
                  flush=True)
            rows = []
            for i, order in enumerate([ARMS, ARMS[::-1], *plan["orders"]]):
                record = {}
                for arm in order:
                    active = runtime.active(restore=arm == "prefill_and_decode") if arm in ARMS[2:] else nullcontext()
                    with active:
                        record[arm], _ = resident.stream(model, prompt, devices)
                    if record[arm]["delivered"] != expected:
                        raise ValueError(f"Lost the audited host-visible output sequence in {arm}")
                if i >= 2:
                    rows.append({"order": order, "results": record})
                    save(REPORT / f"{name}_rounds.json", rows)
                    print("32B combined round", name, len(rows), flush=True)
            data = {}
            for metric in resident.MEASURES:
                values = [{arm: row["results"][arm][metric] for arm in ARMS} for row in rows]
                aa = resident.bootstrap_percent(
                    [100 * (r["native_a"] / r["native_b"] - 1) for r in values], rng, 10_000)
                fair = max(abs(bound) for bound in aa["ci95_pct"]) <= 5
                contrasts = {arm: resident.bootstrap_percent(
                    [100 * (r[arm] / ((r["native_a"] + r["native_b"]) / 2) - 1) for r in values], rng, 10_000)
                    for arm in ARMS[2:]}
                data[metric] = {"native_AA": aa, "qualified": fair, "contrasts": contrasts,
                                "confirmed_lower": {k: fair and v["ci95_pct"][1] < 0 for k, v in contrasts.items()}}
            results[name] = data
            save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "cases": results})
            del runtime
            resident.synchronize(devices)
            torch.cuda.empty_cache()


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
