"""Probe the two CUDA workspace families that were excluded from the serial benchmark."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re

from safetensors import safe_open
import torch
import torch.nn.functional as F

import bench_olmo32b_spectral_vector_split as serial
from olmo32b_parallel_split_projection import ParallelSplit
from olmo32b_vector_split_projection import VectorSplit


ROOT = serial.spectral.grouped.REPORT / serial.spectral.ROLE
ADMISSION = ROOT / "vector_split_projection/c4_b2_1280_independent/projection_admission.json"
PROTOCOL = ROOT / "vector_split_projection/protocol.json"
FAMILY = re.compile(r"cutlass_75_tensorop_(?:bf16_)?s1688gemm_bf16_(128|256)x128_tn_align1")
PRECISION = re.compile(r"splitKreduce_kernel<32, 16, int, (float|__nv_bfloat16),")


def parallel_signature(row):
    if len(row["dispatch"]) != 2 or not row["name"].endswith("_k") or row["width"] % 2 == 0:
        return None
    gemm, reduce = row["dispatch"]
    mma, work = FAMILY.search(gemm["name"]), PRECISION.search(reduce["name"])
    if not mma or not work or not gemm["grid"]:
        return None
    precision = "fp32" if work.group(1) == "float" else "bf16"
    tile, parts = int(mma.group(1)), gemm["grid"][2]
    if (precision, tile, parts) not in (("fp32", 256, 2), ("fp32", 256, 3), ("bf16", 128, 5)):
        return None
    return precision, tile, parts


def spans(k, parts):
    return sorted({n for tile in (16, 32, 64, 128, 256)
                   for n in (k // (parts * tile) * tile, -(-k // (parts * tile)) * tile) if n > 0})


def orders(precision, parts):
    if parts == 2:
        return ("forward",)
    return ("forward", "reverse") if precision == "fp32" else ("forward", "reverse", "bf16_forward")


@torch.inference_mode()
def run(binary, output, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    backend = ParallelSplit(binary)
    plan = json.loads(PROTOCOL.read_text())
    case, = [row for row in plan["cases"] if len(row["ids"]) == 2]
    source = serial.experiment.base.SOURCE
    student = serial.spectral.PACKAGE
    embed = "model.embed_tokens.weight"
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(source / index[embed], framework="pt", device="cpu") as shard:
        h = shard.get_tensor(embed)[torch.tensor(case["ids"])].to(device)
    weights = json.loads((student / "model.safetensors.index.json").read_text())["weight_map"]
    result = {"description": "Real frozen C4 input embeddings used as one shared input for all K weights.",
              "prefix": case["documents"], "rows": []}
    for row in json.loads(ADMISSION.read_text())["rows"]:
        signature = parallel_signature(row)
        if not signature:
            continue
        precision, tile, parts = signature
        layer = int(row["name"].split("_")[1]) - 1
        key = f"model.layers.{layer}.self_attn.k_proj.weight"
        with safe_open(student / weights[key], framework="pt", device=str(device)) as saved:
            w = saved.get_tensor(key)
        n = w.shape[0]
        reference = F.linear(h, w)
        backing = VectorSplit.packed(w, n)
        tested = []
        for span in spans(h.shape[-1], parts):
            workspace = backend.workspace(h, backing, n, parts, span, precision, packed=True)
            for order in orders(precision, parts):
                observed = backend.reduce(workspace, h.shape[:-1], n, order)
                errors = serial.bit_errors(reference, observed)
                record = {"span": span, "order": order, "precision": precision, "errors": errors}
                if errors["different"] == 0:
                    record["timing"] = serial.measure(lambda: F.linear(h, w),
                                                      lambda: backend.project(h, backing, n, parts, span, precision,
                                                                              True, order),
                                                      {"timing_rounds": 5, "graph_replays": 6})
                tested.append(record)
        result["rows"].append({"name": row["name"], "width": n, "parts": parts, "tile": tile,
                               "dispatch": row["dispatch"], "attempts": tested})
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(row["name"], n, precision, parts, [(x["span"], x["order"], x["errors"]["different"],
                                                round(x["timing"]["relative_pct"], 2) if "timing" in x else None)
                                               for x in tested], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=5)
    cli.add_argument("--binary", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with (serial.experiment.base.ROOT.parent / f"cuda{a.device}.lease").open("r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.binary, a.output, torch.device(f"cuda:{a.device}"))
