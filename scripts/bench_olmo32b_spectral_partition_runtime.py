"""Measure the qualified spectral-partition student and its full 32B teacher."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_static_refit_prefill_norm as previous
import olmo32b_rare_output_grouped as grouped
import torch


ROLE = "spectral_partition"
experiment, resident = previous.experiment, previous.resident
PACKAGE = grouped.OUT / ROLE


def freeze(folder, devices):
    old = experiment.REPORT / previous.control.existing.probe.ROLE / "gqa_prefill_norm/protocol.json"
    quality = grouped.REPORT / ROLE
    lock = grouped.REPORT / "protocol.json"
    gate = quality / "original_utility/quality_gate_decisions.json"
    holdout = quality / "holdout.json"
    manifest = PACKAGE / grouped.first.accepted.MANIFEST
    source = experiment.base.SOURCE
    base = experiment.base.read(old)
    reference = experiment.base.read(gate)[f"rare_output_{ROLE}"]
    parameters = experiment.base.read(manifest)["physical_parameters"]
    if reference["qualification"] != "pass" or reference["parameters"] != parameters:
        raise ValueError("The exact physical package must pass the original utility gate")
    if experiment.shared.sha256(PACKAGE / "tokenizer.json") != experiment.shared.sha256(source / "tokenizer.json"):
        raise ValueError("Teacher and student tokenizer bytes differ")
    old_overlay = experiment.OUT / previous.control.existing.probe.ROLE / "overlay.json"
    new_overlay = PACKAGE / "overlay.json"
    old_shapes, new_shapes = (experiment.base.read(f) for f in (old_overlay, new_overlay))
    if any(old_shapes[key] != new_shapes[key] for key in ("projections", "ffn_widths")):
        raise ValueError("The new model must reuse the measured Q/K and FFN body layouts")
    plan = {**base, "devices": list(map(str, devices)), "package": str(PACKAGE), "role": ROLE,
            "physical_parameters": parameters, "teacher_parameters": reference["teacher_parameters"],
            "primary": "request_ms and ttft_ms", "quality_holdout": experiment.base.read(holdout),
            "source_sha256": {str(path): experiment.shared.sha256(path) for path in (
                old, lock, gate, holdout, manifest, old_overlay, new_overlay, source / "source.json",
                source / "model.safetensors.index.json", Path(__file__), Path(grouped.__file__),
                Path(grouped.anchors.__file__), Path(previous.__file__),
                Path("src/drydistill/compact_gqa_prefill_norm.py"))}}
    out = folder / "protocol.json"
    if out.exists() and experiment.base.read(out) != plan:
        raise ValueError("Use a fresh result directory for a changed spectral runtime benchmark")
    experiment.shared.save(out, plan)
    return plan


@torch.inference_mode()
def run(folder, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(folder, devices)
    with patch.object(resident, "SPLIT", (32,)):
        teacher = resident.allocate(experiment.base.SOURCE, devices)
    print("Complete teacher loaded and verified", flush=True)
    with patch.object(grouped.anchors, "AnchoredReadout", grouped.LocalReadout):
        student = grouped.anchors.load(PACKAGE, devices)
    models = {"teacher": teacher, "student": student}
    residency = previous.control.physical_receipt(models, devices)
    if residency["models"]["student"]["parameters"] != plan["physical_parameters"]:
        raise ValueError("Reloaded spectral student parameter count differs from the frozen count")
    experiment.shared.save(folder / "residency.json", residency)
    print("Both models resident, spectral readout installed", flush=True)
    with experiment.shared.olmo_layer_rope(teacher), experiment.shared.olmo_layer_rope(student):
        rows = {}
        for case in plan["cases"]:
            rows[case["name"]] = previous.benchmark(case, models, devices, folder, plan)
            experiment.shared.save(folder / "result.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as leases:
        for gpu in (4, 7):
            lease = leases.enter_context((experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device("cuda:4"), torch.device("cuda:7")])
