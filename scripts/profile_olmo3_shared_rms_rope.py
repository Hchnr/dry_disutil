"""Trace real mixed-prefix stages with and without the shared-memory epilogue."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_neighbor_projection as neighbor
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import torch
from bench_olmo3_slot_shared_rms_rope import make_bank
from profile_olmo3_neighbor_projection_phases import markers

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder


@contextmanager
def mark_call(obj, name, label):
    original = getattr(obj, name)

    def call(*args):
        with torch.cuda.nvtx.range(label):
            return original(*args)

    with patch.object(obj, name, call):
        yield


@torch.inference_mode()
def trace(args):
    plan, parent, mixed, _ = neighbor.frozen(args)
    args.output.mkdir(parents=True, exist_ok=False)
    catalog = parent["plans"]
    if args.domain == "pg19":
        neighbor.verify_receipt(args.neighbors, "qualification.json")
        catalog = catalog | json.loads((args.neighbors / "registry.json").read_text())["plans"]
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    kernel = SharedRMSRoPE(args.rms_binary, device, cooperative=True)
    models = {"teacher": serving.load_checkpoint(serving.TEACHER, device),
              "student": serving.load_checkpoint(serving.STUDENT, device)}
    layers = {"teacher": serving.FlashPrefillLayer, "student": _DirectPrefillLayer}
    lengths = {len(row["prompt"]) for row in plan["requests"]}
    jobs = sorted(enumerate(mixed[:serving.BATCH]), key=lambda item: len(item[1]["prompt"]))[:5]
    jobs = [(slot, torch.tensor([row["prompt"]], device=device)) for slot, row in jobs]
    with olmo_layer_rope(models["teacher"]), olmo_layer_rope(models["student"]):
        dense = StaticDecoder(models["teacher"], serving.BATCH, plan["capacity"], packed=False)
        thin = fusion.SameDecode(models["student"], serving.BATCH, plan["capacity"])
        services = {"teacher": serving.SlotService(dense, layers["teacher"]),
                    "student": serving.SlotService(thin, layers["student"])}
        services["student"].compact_prefill = epilogue.CompactOlmo3SlotPrefillRotary(models["student"])
        dispatch, _ = bounded.attach(args, plan, {"plans": catalog}, services["student"])
        banks = {}
        for role, service in services.items():
            teacher = role == "teacher"
            ctor = DenseOlmo3SlotPrefillRotary if teacher else epilogue.CompactOlmo3SlotPrefillRotary
            projection = None if teacher else dispatch
            banks[role] = {"original": make_bank(service, ctor(models[role]), projection, lengths, 1),
                           "fused": make_bank(service, SharedSlotPrefillRotary(models[role], kernel, dense=teacher),
                                              projection, lengths, 1)}
        for paths in banks.values():
            for bank in paths.values():
                for slot, ids in jobs:
                    bank(ids, slot).argmax(-1).item()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            for slot, ids in jobs:
                for role, paths in banks.items():
                    for variant, bank in paths.items():
                        n = ids.shape[1]
                        route = "graph" if n in lengths else "eager"
                        with (markers(models[role], layers[role]),
                              mark_call(dispatch, "linear", "phase.qk_custom_or_native"),
                              mark_call(kernel, "launch", "phase.qk_fused_finish"),
                              torch.cuda.nvtx.range(f"item.{role}.{variant}.{n}.{route}")):
                            token = bank(ids, slot).argmax(-1).item()
                        print(role, variant, n, token, flush=True)
        finally:
            torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    for key in ("binary", "rms-binary", "registry", "neighbors", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    trace(p.parse_args())
