"""Check the exact same B2x1280 compact K GEMMs under the cuBLASLt preference."""

import argparse
import fcntl
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.nn.functional as F

import audit_olmo_b2_long_qk_dispatch as dispatch
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

profile, old = dispatch.profile, dispatch.old
ROOT = dispatch.ROOT / "cublaslt"
LOCK = ROOT / "protocol.json"
ROLES = ("default", "cublaslt")


@contextmanager
def library(selection):
    before = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library(selection)
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(before)


def freeze():
    parent, _ = dispatch.freeze()
    source = dispatch.ROOT / "c4_gpu3.json"
    plan = {"source_sha256": sha256(__file__), "dispatch_protocol_sha256": sha256(dispatch.LOCK),
            "dispatch_result_sha256": sha256(source), "layers": list(profile.LAYERS), "case": parent["cases"]["c4"],
            "gpu": 3, "repeats": 16, "replays_per_repeat": 16,
            "scope": "The only extra intervention is selecting cuBLASLt for the very same compact K logical "
                     "GEMM, without changing shape, output strides, weights or activation values. Keep default "
                     "native output and sparse runtime as reference. Compare all raw BF16 bits before any "
                     "claim of deployability. Record selected actual kernels, as preference may fall back."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and old.prior.read(LOCK) != plan:
        raise ValueError("The cuBLASLt probe protocol changed")
    if not LOCK.exists():
        save(LOCK, plan)
    return parent, plan


@torch.inference_mode()
def run(parent, plan):
    path = ROOT / "result.json"
    index = plan["gpu"]
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as fd, patch.object(old, "GPU", index):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise FileExistsError(path)
        before = old.snapshot()
        if before["memory.free"] < 22 * 1024 or before["name"] != "NVIDIA H100 80GB HBM3":
            raise RuntimeError("Expected matching H100 and 22 GiB free")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        role = old.ROLES[1]
        w = profile.long.current.Weight(role, parent["models"][role], device)
        runtime = CompactOlmo3RMSScalarWritePairs(w.model)
        cpu, _ = profile.long.current.tensor_inputs(plan["case"], 2, device)
        with olmo_layer_rope(w.model), library("default"):
            states = profile.hidden_states(dispatch.WeightScope(w, runtime), cpu)
        evidence = {"protocol_sha256": sha256(LOCK), "gpu_before": before, "layers": []}
        for i, hidden in states.items():
            k = runtime.pairs[i].weights[1]
            with library("default"):
                expected = {"k": F.linear(hidden, k)}
            arms = {}
            for choice in ROLES:
                with library(choice):
                    graph, spans, diff = dispatch.raw_graph(hidden, {"k": k}, "k", expected)
                    arms[choice] = graph, spans, diff, dispatch.profiler(hidden, k)
            rows = []
            for j in range(plan["repeats"]):
                values = {}
                for choice in ROLES if j % 2 == 0 else ROLES[::-1]:
                    g = arms[choice][0]
                    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    a.record()
                    for _ in range(plan["replays_per_repeat"]):
                        g.replay()
                    b.record()
                    b.synchronize()
                    values[choice] = a.elapsed_time(b) / plan["replays_per_repeat"]
                rows.append(values)
            row = {"layer_one_based": i + 1, "k_output_width": k.shape[0], "bf16_elements": expected["k"].numel(),
                   "different_bf16_values": {r: a[2]["k"] for r, a in arms.items()},
                   "cuda_kernels": {r: a[3] for r, a in arms.items()},
                   "median_ms": {r: median(x[r] for x in rows) for r in ROLES}, "rounds_ms": rows}
            evidence["layers"].append(row)
            save(path, evidence)
            print({k: v for k, v in row.items() if k != "rounds_ms"}, flush=True)
        evidence["gpu_after"] = old.snapshot()
        save(path, evidence)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run"))
    args = p.parse_args()
    inherited, locked = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(inherited, locked)
