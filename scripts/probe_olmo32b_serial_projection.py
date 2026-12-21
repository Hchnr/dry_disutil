"""Replay only native CUDA projection dispatch families with a matching arithmetic template."""

import argparse
import ctypes
import fcntl
import re
import subprocess
from pathlib import Path
from statistics import median

import probe_olmo32b_quartet_projection_alignment as sibling
import torch
from probe_olmo_b2_odd_k_segments import profile
from score_sharded_olmo_qk import TensorShards, source_index
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save

release = sibling.release
ROOT = sibling.ROOT
REPORT = ROOT / "serial_projection"
NATIVE = re.compile(r"cutlass_75_tensorop_bf16_s1688gemm_bf16_(128|256)x128_tn_align1")
SOURCE = Path(__file__).with_name("olmo32b_serial_projection.cu")
SCRATCH = release.ROOT / "quartet_ffn_protection/serial_projection"
CUTLASS = Path("/usr/local/lib/python3.12/dist-packages/nvidia/mathdx/external/cutlass/include")


def compile_kernel():
    SCRATCH.mkdir(exist_ok=True)
    binary = SCRATCH / "serial_projection.so"
    subprocess.run(["nvcc", "-shared", "-Xcompiler=-fPIC", "-O3", "--expt-relaxed-constexpr",
                    "-arch=sm_90", f"-I{CUTLASS}", str(SOURCE.resolve()), "-o", str(binary)], check=True)
    return binary


def freeze(device, binary):
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    plan = {
        "source_sha256": sha256(SOURCE), "runner_sha256": sha256(Path(__file__)),
        "benchmark_sha256": sha256(ROOT / "protocol.json"),
        "pad_probe_sha256": sha256(sibling.REPORT / "result.json"),
        "kernel_sha256": sha256(binary), "gpu": str(device), "native_family": NATIVE.pattern,
        "scope": "Native-family shape checks with actual weights and the same first-layer activations as padding "
                 "test. Include both full-prefill shapes. Register the actual CTA geometry and grid split only. "
                 "Require complete BF16 equality on the full controlled x and sign/scale-mixed fixed holdout x, "
                 "including the rank columns. Local paired timing only after both comparisons pass.",
        "layers": [i + 1 for i in sibling.LAYERS],
    }
    if lock.exists() and sibling.read(lock) != plan:
        raise ValueError("The exact projection probe changed after freezing")
    if not lock.exists():
        save(lock, plan)
    return plan


class Kernel:
    def __init__(self, binary):
        self.handle = ctypes.CDLL(str(binary))
        self.call = self.handle.segmented_projection
        self.call.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.call.restype = ctypes.c_int

    def projection(self, x, weight, tile, parts):
        m, k, n = x.numel() // x.size(-1), x.size(-1), weight.size(0)
        out = torch.empty((*x.shape[:-1], n), dtype=torch.bfloat16, device=x.device)
        scratch = torch.empty(((m + tile - 1) // tile) * ((n + 127) // 128), dtype=torch.int32, device=x.device)
        state = self.call(x.data_ptr(), weight.data_ptr(), out.data_ptr(), scratch.data_ptr(), m, n, k, parts, tile,
                          torch.cuda.current_stream(x.device).cuda_stream)
        if state != 0:
            raise RuntimeError(f"CUTLASS rejected this original dimension family: {state}")
        return out


def timing(x, w, custom):
    def measure(fn):
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record()
        y = fn()
        after.record()
        after.synchronize()
        return before.elapsed_time(after) * 1000, y

    for _ in range(4):
        F.linear(x, w)
        custom(x)
    torch.cuda.synchronize(x.device)
    native = lambda: F.linear(x, w)
    fast = lambda: custom(x)
    samples = []
    for i in range(20):
        arms = (("native_a", native), ("fast", fast), ("native_b", native))
        if i % 2:
            arms = arms[::-1]
        row = {}
        for role, fn in arms:
            row[role], value = measure(fn)
            del value
        samples.append(row)
    return {
        "native_us": median((r["native_a"] + r["native_b"]) / 2 for r in samples),
        "fast_us": median(r["fast"] for r in samples),
        "local_relative_pct": median(100 * (r["fast"] / ((r["native_a"] + r["native_b"]) / 2) - 1)
                                     for r in samples),
        "aa_relative_pct": median(100 * (r["native_a"] - r["native_b"]) / ((r["native_a"] + r["native_b"]) / 2)
                                  for r in samples),
        "samples": samples,
    }


@torch.inference_mode()
def run(device, binary):
    plan = freeze(device, binary)
    pkg = release.DEFAULT_PACKAGE
    descriptor = sibling.read(pkg / "overlay.json")
    kernel = Kernel(binary)
    results = []
    with TensorShards(pkg, source_index(pkg)) as tensors:
        cases = sibling.inputs(sibling.read(ROOT / "protocol.json"), tensors, device)
        cases.pop("single_tail")
        for i in sibling.LAYERS:
            for side in ("q", "k"):
                name = f"model.layers.{i}.self_attn.{side}_proj.weight"
                w = tensors.weight(name).to(device)
                if descriptor["projections"][side][i].get("diagonal", False):
                    w = w[:-1]
                for label, x in cases.items():
                    native = F.linear(x, w)
                    entries = profile(x, w, SCRATCH)
                    found = [(entry, NATIVE.search(entry["name"])) for entry in entries if entry["args"].get("grid")]
                    found = [(entry, match) for entry, match in found if match]
                    record = {"name": name, "shape": list(x.shape), "width": w.size(0), "case": label,
                              "cuda_dispatch": entries, "eligible": len(found) == 1}
                    if len(found) == 1:
                        entry, match = found[0]
                        tile, parts = int(match.group(1)), entry["args"]["grid"][2]
                        try:
                            def fast(q):
                                return kernel.projection(q, w, tile, parts)
                            y = fast(x)
                            g = torch.Generator(device=device).manual_seed(20261220)
                            query = torch.randn(x.shape, dtype=torch.bfloat16, device=device, generator=g)
                            query *= (2 if side == "k" else 1)
                            extra = F.linear(query, w)
                            extra_fast = fast(query)
                            mismatch = int((native.view(torch.int16) != y.view(torch.int16)).sum())
                            additional = int((extra.view(torch.int16) != extra_fast.view(torch.int16)).sum())
                            record.update(tile_m=tile, split_k=parts, coordinates=native.numel(),
                                          actual_mismatches=mismatch, random_mismatches=additional)
                            if mismatch + additional == 0:
                                record["timing"] = timing(x, w, fast)
                        except RuntimeError as err:
                            record["candidate_error"] = str(err)
                    print(label, name, w.size(0), "exact", record.get("actual_mismatches"),
                          "pct", record.get("timing", {}).get("local_relative_pct"),
                          "dispatch", [e["name"][:95] for e in entries if e["args"].get("grid")], flush=True)
                    results.append(record)
                    save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"),
                                                  "observations": results, "complete": False})
                del w
    save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"),
                                  "observations": results, "complete": True, "runner": plan["gpu"]})


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--device", type=int, default=3)
    value = args.parse_args()
    device = torch.device(f"cuda:{value.device}")
    binary = compile_kernel()
    with (release.ROOT.parent / f"cuda{value.device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device, binary)
