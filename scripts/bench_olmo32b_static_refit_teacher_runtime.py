"""Pair the qualified static-refit Q/K runtime with its complete official teacher."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_static_refit_paired_runtime as existing
import numpy as np
import torch


resident = existing.resident
experiment = existing.experiment
ARMS = ("teacher_a", "teacher_b", "student_native", "student_paired_qk")
ORDERS = [tuple(ARMS[i] for i in order) for order in resident.ORDERS] * 2


def freeze(output, devices, source, student, *, case=None, extra_files=()):
    accepted = existing.REPORT / "protocol.json"
    gate = existing.REPORT.parent / "original_utility/quality_gate_decisions.json"
    if next(iter(experiment.base.read(gate).values()))["qualification"] != "pass":
        raise ValueError("The current student is missing its original-utility admission")
    previous = experiment.base.read(accepted)
    if case is None:
        case, = [row for row in previous["cases"] if row["name"] == "pg19_b1_4608"]
        if len(case["ids"]) != 1 or len(case["ids"][0]) != 4608:
            raise ValueError("Expected the previously frozen long PG-19 request")
    if previous["steps"] != resident.STEPS:
        raise ValueError("The generation budget differs from the already accepted runtime")
    if experiment.shared.sha256(student / "tokenizer.json") != experiment.shared.sha256(source / "tokenizer.json"):
        raise ValueError("Teacher and student token IDs have different meanings")
    plan = {"case": case, "steps": resident.STEPS, "orders": [list(order) for order in ORDERS], "devices": list(map(str, devices)),
            "split_after_layer": 32, "seed": 8495531, "draws": 10_000, "teacher_aa_bound_pct": 5,
            "teacher": str(source), "student": str(student), "dtype": "BF16", "sdpa": True,
            "deterministic": True, "codec_graph": False, "same_device_residency": True,
            "sha256": {str(p): experiment.shared.sha256(p) for p in (
                accepted, gate, source / "source.json", source / "model.safetensors.index.json",
                student / experiment.MANIFEST, Path(__file__), Path(existing.__file__), Path(resident.__file__),
                Path("src/drydistill/compact_pair_prefill.py"), Path("src/drydistill/olmo_rope.py"), *extra_files)}}
    path = output / "protocol.json"
    if path.exists() and experiment.base.read(path) != plan:
        raise ValueError("Existing output has a different frozen benchmark")
    experiment.shared.save(path, plan)
    return plan


def physical_receipt(models, devices):
    rows = {}
    wanted = set(map(str, devices))
    for role, model in models.items():
        sizes = {str(d): 0 for d in devices}
        for tensor in model.parameters():
            if str(tensor.device) not in wanted or tensor.dtype != torch.bfloat16:
                raise ValueError("Found offloaded or non-BF16 parameters")
            sizes[str(tensor.device)] += tensor.numel()
        for i, layer in enumerate(model.model.layers):
            if {str(p.device) for p in layer.parameters()} != {str(devices[i >= 32])}:
                raise ValueError("Teacher/student layers must use exactly the same split")
        rows[role] = {"parameters": sum(sizes.values()), "physical_parameter_bytes_by_device": {
            device: n * 2 for device, n in sizes.items()}}
    return {"models": rows, "process_allocated_bytes": {str(d): torch.cuda.memory_allocated(d) for d in devices},
            "devices": {str(d): resident.gpu_snapshot(d) for d in devices}}


def summarize(plan, rounds):
    rng = np.random.default_rng(plan["seed"])
    metrics = {}
    for key in resident.MEASURES:
        values = [{name: row["results"][name][key] for name in ARMS} for row in rounds]
        absolute = {arm: median(row[arm] for row in values) for arm in ARMS}
        absolute["teacher_arm_mean"] = median((r["teacher_a"] + r["teacher_b"]) / 2 for r in values)
        comparison = {}
        for arm, base in (("teacher_a", "teacher_b"), ("student_native", "teacher_arm_mean"),
                          ("student_paired_qk", "teacher_arm_mean"), ("student_paired_qk", "student_native")):
            result = [100 * (r[arm] / ((r["teacher_a"] + r["teacher_b"]) / 2 if base == "teacher_arm_mean"
                                      else r[base]) - 1) for r in values]
            comparison[f"{arm}_vs_{base}"] = resident.bootstrap_percent(result, rng, plan["draws"])
        aa = comparison["teacher_a_vs_teacher_b"]["ci95_pct"]
        metrics[key] = {"median_ms": absolute, "paired_percent": comparison,
                        "teacher_AA_pass": max(map(abs, aa)) <= plan["teacher_aa_bound_pct"]}
    return {"rounds": len(rounds), "primary_metric": "request_ms", "metrics": metrics}


@torch.inference_mode()
def run(output, devices, freeze_protocol=freeze):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    source = experiment.base.SOURCE
    student = experiment.OUT / existing.probe.ROLE
    plan = freeze_protocol(output, devices, source, student)
    with patch.object(resident, "SPLIT", (32,)):
        teacher = resident.allocate(source, devices)
    print("Complete teacher loaded", flush=True)
    with patch.object(experiment.multi, "ROLE", existing.probe.ROLE):
        candidate = experiment.multi.load_multi(student, devices)
    models = {"teacher": teacher, "student": candidate}
    experiment.shared.save(output / "residency.json", physical_receipt(models, devices))
    print("Both weights resident on both devices", flush=True)
    prompt = torch.tensor(plan["case"]["ids"], device=devices[0])
    with ExitStack() as native:
        for model in models.values():
            native.enter_context(experiment.shared.olmo_layer_rope(model))
        runtime = existing.CompactPairPrefill(candidate, batch=prompt.shape[0])
        expected = {}
        parity = {}
        for which in ("teacher", "student"):
            model = models[which]
            reference = resident.stream(model, prompt, devices, audit=True)
            before = runtime.decode.replays
            with runtime.active(restore=True) if which == "student" else nullcontext():
                alternate = resident.stream(model, prompt, devices, audit=True)
            parity[which] = resident.check_exact(reference, alternate)
            expected[which] = reference[0]["delivered"]
            replays = runtime.decode.replays - before
            parity[which]["actual_paired_qk_replays"] = replays
            if replays != ((resident.STEPS - 1) * len(model.model.layers) if which == "student" else 0):
                raise ValueError("Incomplete actual Q/K replay")
            del reference, alternate
            experiment.shared.save(output / "parity.json", parity)
            print(which, "bitwise parity verified", flush=True)
        rounds = []
        for order in ORDERS:
            values = {}
            for arm in order:
                which = arm.split("_", 1)[0]
                paired = arm.endswith("paired_qk")
                before = runtime.decode.replays
                with runtime.active(restore=True) if paired else nullcontext():
                    values[arm], _ = resident.stream(models[which], prompt, devices)
                if values[arm]["delivered"] != expected[which]:
                    raise ValueError(f"The timed request changed the verified greedy IDs for {arm}")
                replays = runtime.decode.replays - before
                if replays != ((resident.STEPS - 1) * len(models[which].model.layers) if paired else 0):
                    raise ValueError(f"The timed request changed the Q/K replay count for {arm}")
                values[arm]["actual_paired_qk_replays"] = replays
            rounds.append({"order": order, "results": values})
            experiment.shared.save(output / "rounds.json", rounds)
            print("Round", len(rounds), {arm: round(r["request_ms"], 1) for arm, r in values.items()}, flush=True)
        experiment.shared.save(output / "result.json", summarize(plan, rounds))
        print("Finished", output, flush=True)


def main(description=__doc__, default_devices=(1, 6), freeze_protocol=freeze):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--devices", nargs=2, type=int, default=default_devices)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.devices)) != 2 or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use two distinct device indices and CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(args.devices):
            lease = locks.enter_context((experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device(f"cuda:{gpu}") for gpu in args.devices], freeze_protocol)


if __name__ == "__main__":
    main()
