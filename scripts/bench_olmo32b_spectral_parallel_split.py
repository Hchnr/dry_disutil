"""Extend the exact spectral 32B C4 prefill to native parallel split-K projections."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_olmo32b_spectral_vector_split as serial
from olmo32b_parallel_split_projection import ParallelSplit
from probe_olmo32b_parallel_split_projection import ADMISSION, PROTOCOL, parallel_signature
import torch
import torch.nn.functional as F

from drydistill import compact_gqa_prefill_epilogue as epilogue


old, resident, experiment, spectral = serial.old, serial.resident, serial.experiment, serial.spectral
ARMS = serial.ARMS


def freeze(output, devices, parallel_binary, serial_binary):
    inherited = experiment.base.read(PROTOCOL)
    case, = (x for x in inherited["cases"] if len(x["ids"]) == 2)
    if list(map(len, case["ids"])) != [1280, 1280]:
        raise ValueError("The unchanged C4 batch-2 request is required")
    plan = {**inherited, "cases": [case], "devices": list(map(str, devices)), "primary": "ttft_ms",
            "reference": "frozen C4 serial split-K registry and exact prefill epilogue",
            "candidate": "add explicit parallel K workspace and ascending FP32 reduction",
            "parallel_admission": {"minimum_local_speedup": .05, "random_seed": 73031, "timing_rounds": 5,
                                   "graph_replays": 6, "split_spans": {"2": 2560, "3": 1728, "5": 1024},
                                   "reduction_order": "forward", "workspace_storage_options": ["logical", "padded8"]},
            "source_sha256": {str(p): experiment.shared.sha256(p) for p in (
                PROTOCOL, ADMISSION, parallel_binary, serial_binary, Path(__file__), Path(serial.__file__),
                Path(__file__).with_name("olmo32b_parallel_split_projection.cu"),
                Path(__file__).with_name("olmo32b_parallel_split_projection.py"),
                Path(__file__).with_name("probe_olmo32b_parallel_split_projection.py"),
                spectral.PACKAGE / spectral.grouped.first.accepted.MANIFEST)}}
    path = output / "protocol.json"
    if path.exists() and experiment.base.read(path) != plan:
        raise ValueError("The exact parallel split-K benchmark changed after freezing")
    serial.dump(path, plan)
    return plan


def prepare(student, prefix, target, weights, backend, policy):
    modules, frames, dispatch, first = serial.capture_real_inputs(student, prefix, target)
    records = experiment.base.read(ADMISSION)["rows"]
    inherited, proposed = {}, {}
    results = []
    random_inputs = {}
    shape = tuple(prefix.shape) + (5120,)
    for row in records:
        name = row["name"]
        mod = modules[name]
        hidden, reference = frames[name]
        weight = mod.weight[:-1] if mod.diagonal else mod.weight
        n = weight.shape[0]
        if n != row["width"] or tuple(hidden.shape) != shape or dispatch[name] != row["dispatch"]:
            raise ValueError(f"The installed native C4 dispatch does not match the frozen evidence: {name}")
        if "selected" in row:
            store = row["selected"]
            if store == 8:
                weights.install(mod, weights.backend.packed(mod.weight, n))
            inherited[mod.weight.data_ptr()] = (mod, n, row["tile"], row["split_k"], store)
            continue
        signature = parallel_signature(row)
        if not signature:
            continue
        precision, tile, parts = signature
        span = policy["split_spans"][str(parts)]
        order = policy["reduction_order"]
        record = {"name": name, "width": n, "dispatch": dispatch[name], "tile": tile, "parts": parts,
                  "segment": span, "precision": precision, "order": order, "variants": {}}
        results.append(record)
        with torch.cuda.device(hidden.device):
            if hidden.device not in random_inputs:
                gen = torch.Generator(device=hidden.device).manual_seed(policy["random_seed"])
                random_inputs[hidden.device] = torch.randn(hidden.shape, dtype=torch.bfloat16, device=hidden.device,
                                                           generator=gen)
            random = random_inputs[hidden.device]
            random_ref = F.linear(random, weight)
            packed_weight = weights.backend.packed(mod.weight, n)
            accepted = []
            for packed, matrix in ((False, weight), (True, packed_weight)):
                def project(x, matrix=matrix, packed=packed):
                    return backend.project(x, matrix, n, parts, span, precision, packed, order)
                errors = {"actual": serial.bit_errors(reference, project(hidden)),
                          "independent": serial.bit_errors(random_ref, project(random))}
                key = "padded8" if packed else "logical"
                entry = record["variants"][key] = {"errors": errors, "workspace_bytes": parts*prefix.numel()*
                    (((n+7)//8)*8 if packed else n)*(2 if precision == "bf16" else 4)}
                if any(row["different"] for row in errors.values()):
                    continue
                entry["timing"] = serial.measure(lambda: F.linear(hidden, weight), lambda: project(hidden), policy)
                if entry["timing"]["relative_pct"] <= -100*policy["minimum_local_speedup"]:
                    accepted.append((entry["timing"]["alternative_us"], packed, key))
            if accepted:
                _, packed, record["selected"] = min(accepted)
                if packed:
                    weights.install(mod, packed_weight)
                proposed[mod.weight.data_ptr()] = (mod, n, parts, span, precision, packed, order)
    serial.dump(target / "projection_admission.json", {"c4_first_ids": first, "serial_registered": len(inherited),
                                                       "parallel_registered": len(proposed),
                                                       "padding_bytes": weights.padding_bytes, "rows": results})
    print("C4 registered", len(inherited), "existing serial and", len(proposed), "new parallel projections", flush=True)
    if len(inherited) != 64 or len(results) != 10:
        raise ValueError("Expected exactly the 64 inherited and 10 previously excluded C4 projections")
    return inherited, proposed


def benchmark(case, folder, devices, models, weights, backend, plan):
    target = folder / case["name"]
    target.mkdir(exist_ok=True)
    prefix = torch.tensor(case["ids"], device=devices[0])
    inherited, proposed = prepare(models["student"], prefix, target, weights, backend, plan["parallel_admission"])
    if not proposed:
        return {"admitted": False, "reason": "No parallel projection passed the complete BF16 and speed gates"}
    runtime = old.control.existing.CompactPairPrefill(models["student"], batch=prefix.shape[0])
    fused = epilogue.CompactGQAPrefillEpilogue(models["student"], runtime)
    baseline_calls = extra_calls = 0

    def linear(hidden, weight, extra):
        nonlocal baseline_calls, extra_calls
        if tuple(hidden.shape) != (*prefix.shape, 5120):
            return F.linear(hidden, weight)
        pointer = weight.data_ptr()
        parallel = proposed.get(pointer) if extra else None
        if parallel is not None:
            mod, n, parts, span, precision, packed, order = parallel
            matrix = weights.backings[mod] if packed else weight
            extra_calls += 1
            return backend.project(hidden, matrix, n, parts, span, precision, packed, order)
        registered = inherited.get(pointer)
        if registered is None:
            return F.linear(hidden, weight)
        mod, n, tile, parts, store = registered
        matrix = weights.backings[mod] if store == 8 else weight
        baseline_calls += 1
        return weights.backend.project(hidden, matrix, n, tile, parts, store)

    def request(arm, audit=False):
        model = models[arm.split("_", 1)[0]]
        before = runtime.decode.replays, fused.calls, baseline_calls, extra_calls
        compact = arm in ARMS[-2:]
        extra = arm == ARMS[-1]
        with ExitStack() as stack:
            if compact:
                stack.enter_context(runtime.active())
                stack.enter_context(fused.active())
                stack.enter_context(patch.object(epilogue, "F", SimpleNamespace(linear=lambda h, w: linear(h, w, extra))))
            result = resident.stream(model, prefix, devices, audit=audit)
        after = runtime.decode.replays, fused.calls, baseline_calls, extra_calls
        counts = tuple(y-x for x, y in zip(before, after, strict=True))
        expected = (1472, 64, len(inherited), len(proposed) if extra else 0) if compact else (0, 0, 0, 0)
        if counts != expected:
            raise ValueError(f"Unexpected execution counts in {arm}: {counts}")
        result[0]["actual_path_calls"] = counts
        return result

    proofs, ids = {}, {}
    for first, remaining in (("teacher_a", ("teacher_b",)), ("student_native", ARMS[-2:])):
        reference = request(first, audit=True)
        ids[first] = reference[0]["delivered"]
        for arm in remaining:
            observed = request(arm, audit=True)
            try:
                proofs[arm] = resident.check_exact(reference, observed)
            except ValueError as error:
                serial.dump(target / "parity_failed.json", {"arm": arm, "error": str(error)})
                raise
            ids[arm] = ids[first]
            del observed
            serial.dump(target / "parity.json", proofs)
        del reference
    print("Complete C4 full-model BF16 parity passed", flush=True)
    rounds = []
    for order in plan["orders"]:
        results = {}
        for arm in order:
            results[arm], _ = request(arm)
            if results[arm]["delivered"] != ids[arm]:
                raise ValueError("The timed path changed its verified greedy sequence")
        rounds.append({"order": order, "results": results})
        serial.dump(target / "rounds.json", rounds)
        print(len(rounds), {a: (round(x["ttft_ms"], 2), round(x["request_ms"], 2)) for a, x in results.items()}, flush=True)
    return {"admitted": True, "registered_parallel": len(proposed), "metrics": old.stats(rounds, plan["bootstrap_seed"])}


@torch.inference_mode()
def run(folder, devices, parallel_binary, serial_binary):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(folder, devices, parallel_binary, serial_binary)
    with patch.object(resident, "SPLIT", (32,)):
        teacher = resident.allocate(experiment.base.SOURCE, devices)
    with patch.object(spectral.grouped.anchors, "AnchoredReadout", spectral.grouped.LocalReadout):
        student = spectral.grouped.anchors.load(spectral.PACKAGE, devices)
    models = {"teacher": teacher, "student": student}
    serial.dump(folder / "residency.json", old.control.physical_receipt(models, devices))
    with experiment.shared.olmo_layer_rope(teacher), experiment.shared.olmo_layer_rope(student):
        case = plan["cases"][0]
        result = benchmark(case, folder, devices, models, serial.PackedWeights(serial_binary),
                           ParallelSplit(parallel_binary), plan)
        serial.dump(folder / "result.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--parallel-binary", type=Path, required=True)
    cli.add_argument("--serial-binary", type=Path, required=True)
    args = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as handles:
        for gpu in (5, 6):
            lease = handles.enter_context((experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device("cuda:5"), torch.device("cuda:6")], args.parallel_binary, args.serial_binary)
