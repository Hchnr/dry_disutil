"""Validate and time deterministic native Q/K replay on the qualified 32B student."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_quartet_resident as resident
import bench_olmo32b_vocab_static_refit_decode as probe
import numpy as np
import torch

from drydistill.compact_pair_prefill import CompactPairPrefill

experiment = probe.experiment
REPORT = experiment.REPORT / probe.ROLE / "deterministic_paired_runtime"
ARMS = ("native_a", "native_b", "paired_qk", "paired_qk_and_codec")
ORDERS = [tuple(ARMS[i] for i in order) for order in resident.ORDERS] * 2


def freeze(devices, folder):
    source = resident.REPORT / "protocol.json"
    global_source = experiment.GLOBAL / "protocol.json"
    c4 = experiment.base.read(global_source)["fresh"]["records"]
    admissions = experiment.REPORT / probe.ROLE
    expected = experiment.base.read(admissions / "original_utility/quality_gate_decisions.json")
    if next(iter(expected.values()))["qualification"] != "pass":
        raise ValueError("The checkpoint must pass original utility before runtime measurement")
    cases = [{"name": f"c4_b1_{length}", "ids": [row["ids"][:length]], "documents": [row["id"]]}
             for row, length in zip(c4[:2], (192, 384), strict=True)]
    cases += [row for row in experiment.base.read(source)["requests"] if row["name"] == "pg19_b1_4608"]
    plan = {"devices": list(map(str, devices)), "cases": cases, "orders": ORDERS, "steps": resident.STEPS,
            "deterministic_algorithms": True, "same_bf16_checkpoints": True,
            "timing_gate": "Native A/A paired 95% interval within ±5%; optimization upper endpoint below zero.",
            "parity_gate": "Bitwise full logits, greedy IDs and valid KV for both native executions and both graph paths.",
            "sha256": {str(path): experiment.shared.sha256(path) for path in (
                source, global_source, folder / experiment.MANIFEST, admissions / "holdout.json",
                admissions / "original_utility/quality_gate_decisions.json",
                Path(__file__), Path(probe.__file__), Path(resident.__file__),
                Path("src/drydistill/compact_pair_prefill.py"),
                Path("src/drydistill/compact_projection_pair_graph.py"),
                Path("src/drydistill/compact_projection_prefill.py"))}}
    file = REPORT / "protocol.json"
    if file.exists():
        if experiment.base.read(file) != plan:
            raise ValueError("Runtime plan changed after freeze")
    else:
        experiment.shared.save(file, plan)
    return plan


@contextmanager
def route(arm, runtime, codec, accelerated):
    with ExitStack() as stack:
        if arm.startswith("paired_qk"):
            stack.enter_context(runtime.active(restore=True))
        if arm == "paired_qk_and_codec":
            stack.enter_context(patch.object(codec, "forward", accelerated))
        yield


def aggregate(rounds, rng):
    result = {}
    for metric in resident.MEASURES:
        values = [{arm: row["results"][arm][metric] for arm in ARMS} for row in rounds]
        aa = resident.bootstrap_percent([100 * (r["native_a"] / r["native_b"] - 1) for r in values], rng, 10_000)
        stable = max(map(abs, aa["ci95_pct"])) <= 5
        effects = {arm: resident.bootstrap_percent(
            [100 * (r[arm] / ((r["native_a"] + r["native_b"]) / 2) - 1) for r in values], rng, 10_000)
            for arm in ARMS[2:]}
        effects["added_codec"] = resident.bootstrap_percent(
            [100 * (r[ARMS[3]] / r[ARMS[2]] - 1) for r in values], rng, 10_000)
        result[metric] = {"native_AA": aa, "native_stable": stable, "effects": effects,
                          "confirmed": {arm: stable and effect["ci95_pct"][1] < 0
                                        for arm, effect in effects.items()}}
    return result


@torch.inference_mode()
def run(devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    folder = experiment.OUT / probe.ROLE
    plan = freeze(devices, folder)
    with patch.object(experiment.multi, "ROLE", probe.ROLE):
        model = experiment.multi.load_multi(folder, devices)
    codec = model.get_input_embeddings()
    rng = np.random.default_rng(6172201)
    results = {}
    with experiment.shared.olmo_layer_rope(model):
        runtime = CompactPairPrefill(model, batch=1)
        accelerated = probe.capture(codec)
        for row in plan["cases"]:
            name = row["name"]
            prompt = torch.tensor(row["ids"], device=devices[0])
            reference = resident.stream(model, prompt, devices, audit=True)
            gates = {}
            try:
                for arm in ARMS[1:]:
                    before = runtime.decode.replays
                    with route(arm, runtime, codec, accelerated):
                        candidate = resident.stream(model, prompt, devices, audit=True)
                    gates[arm] = resident.check_exact(reference, candidate)
                    gates[arm]["actual_qk_replays"] = runtime.decode.replays - before
                    if arm.startswith("paired_qk") and gates[arm]["actual_qk_replays"] != (
                            resident.STEPS - 1) * len(model.model.layers):
                        raise ValueError("The real request did not execute all paired Q/K graphs")
                    del candidate
            except ValueError as error:
                results[name] = {"admitted": False, "error": str(error), "verified": gates}
                experiment.shared.save(REPORT / "result.json", results)
                print(name, "parity failed", error, flush=True)
                continue
            expected = reference[0]["delivered"]
            del reference
            experiment.shared.save(REPORT / f"{name}_parity.json", gates)
            print(name, "verified deterministic native repetition and both graph arms", flush=True)
            timing = []
            for order in ORDERS:
                values = {}
                for arm in order:
                    with route(arm, runtime, codec, accelerated):
                        values[arm], _ = resident.stream(model, prompt, devices)
                    if values[arm]["delivered"] != expected:
                        raise ValueError("The timed request changed its verified token sequence")
                timing.append({"order": order, "results": values})
            experiment.shared.save(REPORT / f"{name}_rounds.json", timing)
            results[name] = {"admitted": True, "metrics": aggregate(timing, rng)}
            experiment.shared.save(REPORT / "result.json", results)
            print(name, results[name]["metrics"]["request_ms"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices", nargs=2, type=int, default=(1, 6))
    args = cli.parse_args()
    if len(set(args.devices)) != 2 or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Use two distinct device indices and CUBLAS_WORKSPACE_CONFIG=:4096:8")
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(args.devices):
            f = locks.enter_context((experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{gpu}") for gpu in args.devices])
