"""Test exact 32B GQA prefill RMS writeback with both complete model controls."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_static_refit_teacher_runtime as control
import numpy as np
import torch

from drydistill.compact_gqa_prefill_norm import CompactGQAPrefillNorm


resident, experiment = control.resident, control.experiment
ARMS = (*control.ARMS, "student_prefill_norm")
ORDERS = [list(ARMS[i:] + ARMS[:i]) for i in range(len(ARMS))]
PROTOCOLS = ("deterministic_teacher_runtime", "deterministic_teacher_runtime_c4_b2")


def freeze(output, devices, teacher, student):
    previous = experiment.REPORT / control.existing.probe.ROLE
    locks = [previous / name / "protocol.json" for name in PROTOCOLS]
    old = [experiment.base.read(path) for path in locks]
    plan = {"cases": [row["case"] for row in old], "devices": list(map(str, devices)), "split": 32,
            "orders": ORDERS, "steps": resident.STEPS, "bootstrap_seed": 24333713, "draws": 10_000,
            "dtype": "BF16", "primary": "ttft_ms", "same_weight_parity": "full logits and effective KV",
            "teacher_aa_band_pct": 5, "profile_repeats": 3,
            "source_sha256": {str(path): experiment.shared.sha256(path) for path in (
                *locks, teacher / "source.json", teacher / "model.safetensors.index.json",
                student / experiment.MANIFEST, Path(__file__), Path(control.__file__),
                Path("src/drydistill/compact_gqa_prefill_norm.py"))}}
    if [list(map(len, case["ids"])) for case in plan["cases"]] != [[4608], [1280, 1280]]:
        raise ValueError("The original request shapes are required")
    path = output / "protocol.json"
    if path.exists() and experiment.base.read(path) != plan:
        raise ValueError("The prefill benchmark is already frozen")
    experiment.shared.save(path, plan)
    return plan


@contextmanager
def route(arm, runtime, fused):
    with ExitStack() as stack:
        if arm in {"student_paired_qk", "student_prefill_norm"}:
            stack.enter_context(runtime.active())
        if arm == "student_prefill_norm":
            stack.enter_context(fused.active())
        yield


def stats(rows, seed):
    rng = np.random.default_rng(seed)
    results = {}
    for field in resident.MEASURES:
        values = [{a: r["results"][a][field] for a in ARMS} for r in rows]
        for r in values:
            r["teacher_ab"] = (r["teacher_a"] + r["teacher_b"]) / 2
        specs = (("teacher_a", "teacher_b"), ("student_paired_qk", "teacher_ab"),
                 ("student_prefill_norm", "teacher_ab"), ("student_prefill_norm", "student_paired_qk"),
                 ("student_prefill_norm", "student_native"))
        differences = {f"{a}_vs_{b}": resident.bootstrap_percent([100 * (row[a] / row[b] - 1) for row in values],
                                                                   rng, 10_000) for a, b in specs}
        aa = differences["teacher_a_vs_teacher_b"]
        results[field] = {"median_ms": {a: median(r[a] for r in values) for a in (*ARMS, "teacher_ab")},
                          "teacher_AA_pass": max(map(abs, aa["ci95_pct"])) <= 5,
                          "paired_percent": differences}
    return results


def mark_first(model, prefix, devices):
    """Record CUDA event brackets only around comparable stages on each layer's own device."""
    stages = {"qk_ms": 0., "other_attention_ms": 0., "ffn_ms": 0.}
    marks = []
    with ExitStack() as hooks:
        for block in model.model.layers:
            device = block.self_attn.q_proj.weight.device
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

            def stamp(event, target):
                return lambda *_: event.record(torch.cuda.current_stream(target))

            for module, index in ((block.self_attn.q_proj, 0), (block.self_attn.v_proj, 1), (block.mlp, 2)):
                hooks.callback(module.register_forward_pre_hook(stamp(events[index], device)).remove)
            hooks.callback(block.post_feedforward_layernorm.register_forward_hook(stamp(events[3], device)).remove)
            marks.append(events)
        state = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        ids = state.logits[:, -1].argmax(-1).tolist()
        resident.synchronize(devices)
    detail = []
    for layer, events in enumerate(marks, 1):
        row = {key: a.elapsed_time(b) for key, a, b in zip(stages, events[:-1], events[1:], strict=True)}
        detail.append({"layer": layer, **row})
        for key, value in row.items():
            stages[key] += value
    return {"sum": stages, "by_layer": detail, "first_ids": ids}


def benchmark(case, models, devices, output, plan):
    prefix = torch.tensor(case["ids"], device=devices[0])
    runtime = control.existing.CompactPairPrefill(models["student"], batch=prefix.shape[0])
    fused = CompactGQAPrefillNorm(models["student"], runtime)
    path = output / case["name"]
    path.mkdir(exist_ok=True)

    def call(arm, audit=False):
        model = models[arm.split("_", 1)[0]]
        before, count = runtime.decode.replays, fused.calls
        with route(arm, runtime, fused):
            result = resident.stream(model, prefix, devices, audit=audit)
        observed = runtime.decode.replays - before, fused.calls - count
        expected = ((resident.STEPS - 1) * 64 if arm in ARMS[-2:] else 0, 64 if arm == ARMS[-1] else 0)
        if observed != expected:
            raise ValueError(f"Did not run the complete requested path for {arm}: {observed}")
        result[0].update(qk_decode_replays=observed[0], fused_prefill_layers=observed[1])
        return result

    proofs, ids = {}, {}
    for first, others in (("teacher_a", ("teacher_b",)), ("student_native", ARMS[-2:])):
        reference = call(first, audit=True)
        ids[first] = reference[0]["delivered"]
        for arm in others:
            probe = call(arm, audit=True)
            try:
                proofs[arm] = resident.check_exact(reference, probe)
            except ValueError as error:
                experiment.shared.save(path / "parity_failed.json", {"arm": arm, "error": str(error)})
                raise
            ids[arm] = reference[0]["delivered"]
            del probe
            experiment.shared.save(path / "parity.json", proofs)
        del reference
    print(case["name"], "bitwise controls verified", flush=True)

    rows = []
    for order in plan["orders"]:
        results = {}
        for arm in order:
            results[arm], _ = call(arm)
            if results[arm]["delivered"] != ids[arm]:
                raise ValueError(f"The timed {arm} request changed greedy output")
        rows.append({"order": order, "results": results})
        experiment.shared.save(path / "rounds.json", rows)
        print(case["name"], len(rows), {arm: round(row["ttft_ms"], 2) for arm, row in results.items()}, flush=True)
    result = stats(rows, plan["bootstrap_seed"])
    experiment.shared.save(path / "result.json", result)

    profile = []
    arms = ("teacher_a", *ARMS[-2:])
    for i in range(plan["profile_repeats"]):
        order = arms[i:] + arms[:i]
        record = {}
        for arm in order:
            with route(arm, runtime, fused):
                record[arm] = mark_first(models[arm.split("_", 1)[0]], prefix, devices)
            if record[arm]["first_ids"] != ids[arm][0]:
                raise ValueError("The event brackets changed delivery")
        profile.append(record)
    experiment.shared.save(path / "profile.json", profile)
    return result


@torch.inference_mode()
def run(output, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    source, package = experiment.base.SOURCE, experiment.OUT / control.existing.probe.ROLE
    plan = freeze(output, devices, source, package)
    with patch.object(resident, "SPLIT", (32,)):
        teacher = resident.allocate(source, devices)
    with patch.object(experiment.multi, "ROLE", control.existing.probe.ROLE):
        student = experiment.multi.load_multi(package, devices)
    models = {"teacher": teacher, "student": student}
    experiment.shared.save(output / "residency.json", control.physical_receipt(models, devices))
    with experiment.shared.olmo_layer_rope(teacher), experiment.shared.olmo_layer_rope(student):
        output_rows = {}
        for case in plan["cases"]:
            output_rows[case["name"]] = benchmark(case, models, devices, output, plan)
            experiment.shared.save(output / "result.json", output_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in (5, 6):
            lease = locks.enter_context((experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device("cuda:5"), torch.device("cuda:6")])
