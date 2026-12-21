"""Qualify a fixed-split odd-width CUDA replacement on every real 32B prefill projection."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import bench_olmo32b_spectral_prefill_epilogue as prior
from olmo32b_vector_split_projection import VectorSplit
from probe_olmo32b_gemm_output_pitch import capture, time_graph
import torch
from torch import nn
import torch.nn.functional as F

from drydistill import compact_gqa_prefill_epilogue as epilogue
from drydistill.compact_projection_prefill import CompactPrefillRows


spectral, old, resident, experiment = prior.spectral, prior.old, prior.resident, prior.experiment
ARMS = old.ARMS
NATIVE = re.compile(r"cutlass_75_tensorop_bf16_s1688gemm_bf16_(128|256)x128_tn_align1")
LOCK = prior.REPORT_SOURCE.parent.parent / "prefill_epilogue/protocol.json"


def freeze(output, devices, binary):
    base = experiment.base.read(LOCK)
    probes = {"minimum_local_speedup": .05, "random_seed": 7031,
              "timing_rounds": 5, "graph_replays": 6, "tile_family": NATIVE.pattern,
              "proof": "Every output BF16 element on the actual prefix input and on a fixed independent random input."}
    plan = {**base, "devices": list(map(str, devices)), "primary": "ttft_ms",
            "baseline": "same student with accepted pointwise-fused prefill and original GEMMs",
            "candidate": "exact registered fixed-instruction serial split-K on supported odd widths",
            "admission": probes, "source_sha256": {str(p): experiment.shared.sha256(p) for p in (
                LOCK, Path(__file__), Path(__file__).with_name("olmo32b_vector_split_projection.py"),
                Path(__file__).with_name("olmo32b_vector_split_projection.cu"), binary,
                spectral.PACKAGE / spectral.grouped.first.accepted.MANIFEST)}}
    path = output / "protocol.json"
    if path.exists() and experiment.base.read(path) != plan:
        raise ValueError("The odd-width GEMM experiment is already frozen")
    experiment.shared.save(path, plan)
    return plan


def dump(path, data):
    experiment.shared.save(path, data)


def capture_real_inputs(model, prefix, directory):
    modules = {f"projection_{i+1:02d}_{role}": getattr(block.self_attn, f"{role}_proj")
               for i, block in enumerate(model.model.layers) for role in ("q", "k")}
    pointers = {module.weight.data_ptr(): name for name, module in modules.items()}
    frames = {}

    def registered(hidden, weight):
        name = pointers.get(weight.data_ptr())
        if name is None:
            raise ValueError("An unexpected projection entered the native GEMM probe")
        with torch.profiler.record_function(name):
            result = F.linear(hidden, weight)
        frames[name] = hidden.detach(), result.detach()
        return result

    prefill = epilogue.CompactGQAPrefillEpilogue(model, SimpleNamespace(rows=CompactPrefillRows(model)))
    with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA)) as profiler:
        with prefill.active(), patch.object(epilogue, "F", SimpleNamespace(linear=registered)):
            logits = model(input_ids=prefix, use_cache=True, logits_to_keep=1).logits
            first_ids = logits[:, -1].argmax(-1).tolist()
        for dev in set(t.device for t, _ in frames.values()):
            torch.cuda.synchronize(dev)
    path = directory / "native_trace.json"
    profiler.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    labels = {row["name"]: row for row in events if row.get("cat") == "user_annotation" and row["name"] in modules}
    matrices = [row for row in events if row.get("cat") == "cpu_op" and row["name"] == "aten::mm"]
    by_id = {}
    for e in events:
        if e.get("cat") == "kernel":
            by_id.setdefault(e["args"].get("External id"), []).append(
                {"name": e["name"], "grid": e["args"].get("grid"), "device": e["args"].get("device")})
    dispatch = {}
    for label, marker in labels.items():
        dispatch[label] = [e for m in matrices if (m["tid"] == marker["tid"] and
                                                   marker["ts"] <= m["ts"] < marker["ts"]+marker["dur"])
                           for e in by_id.get(m["args"].get("External id"), [])]
    if set(frames) != set(modules) or set(dispatch) != set(modules):
        raise ValueError("Could not attribute all 128 actual Q/K projection launches")
    return modules, frames, dispatch, first_ids


def measure(compare, test, policy):
    a, b = capture(compare), capture(test)
    samples = [[], []]
    for i in range(policy["timing_rounds"]):
        for arm in (i % 2, 1 - i % 2):
            samples[arm].append(time_graph((a, b)[arm][0], policy["graph_replays"]))
    native, alternative = map(median, samples)
    return {"native_us": native, "alternative_us": alternative, "relative_pct": 100 * (alternative/native-1),
            "samples_us": samples}


def bit_errors(reference, candidate):
    orig, alt = reference.view(torch.int16), candidate.view(torch.int16)
    mask = orig != alt
    count = int(mask.sum())
    if not count:
        return {"elements": reference.numel(), "different": 0, "max_abs": 0.0}
    a, b = orig[mask].int(), alt[mask].int()
    sortable = lambda x: torch.where(x < 0, -32768-x, x)
    distance = (sortable(a) - sortable(b)).abs()
    return {"elements": reference.numel(), "different": count,
            "max_abs": float((reference[mask].float() - candidate[mask].float()).abs().max()),
            "within_one_ulp": int((distance <= 1).sum()), "within_four_ulps": int((distance <= 4).sum()),
            "max_ulp": int(distance.max())}


class PackedWeights:
    def __init__(self, binary):
        self.backend = VectorSplit(binary)
        self.backings = {}

    def install(self, module, staged):
        if module not in self.backings:
            self.backings[module] = staged
            module.weight = nn.Parameter(staged[:len(module.weight)], requires_grad=False)

    @property
    def padding_bytes(self):
        return sum((ref.numel()-module.weight.numel())*ref.element_size() for module, ref in self.backings.items())


def prepare(model, prefix, directory, weights, policy):
    modules, frames, dispatch, first = capture_real_inputs(model, prefix, directory)
    registration = {}
    rows = []
    random_inputs = {}
    for name, mod in modules.items():
        hidden, reference = frames[name]
        w = mod.weight[:-1] if mod.diagonal else mod.weight
        n = w.shape[0]
        launches = dispatch[name]
        pattern = NATIVE.search(launches[0]["name"]) if len(launches) == 1 else None
        row = {"name": name, "width": n, "device": str(w.device), "dispatch": launches, "variants": {}}
        rows.append(row)
        if not pattern or not n % 2 or not launches[0]["grid"]:
            continue
        tile, parts = int(pattern.group(1)), launches[0]["grid"][2]
        row.update(tile=tile, split_k=parts)
        with torch.cuda.device(w.device):
            if w.device not in random_inputs:
                random_inputs[w.device] = torch.randn(hidden.shape, device=w.device, dtype=torch.bfloat16,
                                                      generator=torch.Generator(device=w.device).manual_seed(policy["random_seed"]))
            independent = random_inputs[w.device]
            random_ref = F.linear(independent, w)
            packed = weights.backings.get(mod)
            if packed is None:
                packed = weights.backend.packed(mod.weight, n)
            admissible = []
            for store, matrix in ((1, w), (8, packed)):
                def project(x, matrix=matrix, store=store):
                    return weights.backend.project(x, matrix, n, tile, parts, store)
                errors = {"actual": bit_errors(reference, project(hidden)),
                          "independent": bit_errors(random_ref, project(independent))}
                row["variants"][str(store)] = record = {"errors": errors}
                if any(e["different"] for e in errors.values()):
                    continue
                record["timing"] = measure(lambda: F.linear(hidden, w), lambda: project(hidden), policy)
                if record["timing"]["relative_pct"] <= -100*policy["minimum_local_speedup"]:
                    admissible.append((record["timing"]["alternative_us"], store))
            if admissible:
                _, store = min(admissible)
                row["selected"] = store
                if store == 8:
                    weights.install(mod, packed)
                registration[mod.weight.data_ptr()] = (mod, n, tile, parts, store)
    dump(directory / "projection_admission.json", {"rows": rows, "first_ids": first,
                                                   "registered": len(registration), "padding_bytes": weights.padding_bytes})
    print(directory.name, "registered", len(registration), "out of", len(rows),
          "with", weights.padding_bytes, "padding bytes", flush=True)
    return registration


def benchmark(case, folder, devices, models, weights, plan):
    out = folder / case["name"]
    out.mkdir(exist_ok=True)
    prefix = torch.tensor(case["ids"], device=devices[0])
    registration = prepare(models["student"], prefix, out, weights, plan["admission"])
    if not registration:
        return {"admitted": False, "reason": "No real exact projection met the predeclared local speed gate"}
    runtime = old.control.existing.CompactPairPrefill(models["student"], batch=prefix.shape[0])
    fused = epilogue.CompactGQAPrefillEpilogue(models["student"], runtime)
    calls = 0

    def linear(hidden, weight):
        nonlocal calls
        spec = registration.get(weight.data_ptr()) if hidden.shape == (*prefix.shape, 5120) else None
        if spec is None:
            return F.linear(hidden, weight)
        mod, n, tile, parts, store = spec
        matrix = weights.backings[mod] if store == 8 else weight
        calls += 1
        return weights.backend.project(hidden, matrix, n, tile, parts, store)

    def request(arm, audit=False):
        model = models[arm.split("_", 1)[0]]
        before = runtime.decode.replays, fused.calls, calls
        with ExitStack() as stack:
            if arm in ARMS[-2:]:
                stack.enter_context(runtime.active())
                stack.enter_context(fused.active())
            if arm == ARMS[-1]:
                stack.enter_context(patch.object(epilogue, "F", SimpleNamespace(linear=linear)))
            result = resident.stream(model, prefix, devices, audit=audit)
        after = runtime.decode.replays, fused.calls, calls
        real = tuple(y-x for x, y in zip(before, after, strict=True))
        expected = (1472 if arm in ARMS[-2:] else 0, 64 if arm in ARMS[-2:] else 0,
                    len(registration) if arm == ARMS[-1] else 0)
        if real != expected:
            raise ValueError(f"Unexpected per-request kernel coverage in {arm}: {real}")
        result[0]["actual_path_calls"] = real
        return result

    proofs = {}
    ids = {}
    for native, children in (("teacher_a", ("teacher_b",)), ("student_native", ARMS[-2:])):
        expected = request(native, audit=True)
        ids[native] = expected[0]["delivered"]
        for child in children:
            observed = request(child, audit=True)
            try:
                proofs[child] = resident.check_exact(expected, observed)
            except ValueError as error:
                if child != ARMS[-1]:
                    raise
                dump(out / "parity_failed.json", {"arm": child, "error": str(error)})
                return {"admitted": False, "reason": str(error)}
            ids[child] = ids[native]
            del observed
            dump(out / "parity.json", proofs)
        del expected
    print(case["name"], "full-model BF16 parity passed", flush=True)
    rounds = []
    for order in plan["orders"]:
        values = {}
        for arm in order:
            values[arm], _ = request(arm)
            if values[arm]["delivered"] != ids[arm]:
                raise ValueError("A timed request changed the verified greedy outputs")
        rounds.append({"order": order, "results": values})
        dump(out / "rounds.json", rounds)
        print(case["name"], len(rounds), {a: round(row["ttft_ms"], 2) for a, row in values.items()}, flush=True)
    return {"admitted": True, "registered": len(registration), "metrics": old.stats(rounds, plan["bootstrap_seed"])}


@torch.inference_mode()
def run(folder, devices, binary):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(folder, devices, binary)
    with patch.object(resident, "SPLIT", (32,)):
        teacher = resident.allocate(experiment.base.SOURCE, devices)
    with patch.object(spectral.grouped.anchors, "AnchoredReadout", spectral.grouped.LocalReadout):
        student = spectral.grouped.anchors.load(spectral.PACKAGE, devices)
    models = {"teacher": teacher, "student": student}
    dump(folder / "residency.json", old.control.physical_receipt(models, devices))
    weights = PackedWeights(binary)
    with experiment.shared.olmo_layer_rope(teacher), experiment.shared.olmo_layer_rope(student):
        results = {}
        for case in plan["cases"]:
            results[case["name"]] = benchmark(case, folder, devices, models, weights, plan)
            dump(folder / "result.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as handles:
        for gpu in (5, 6):
            lease = handles.enter_context((experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device("cuda:5"), torch.device("cuda:6")], args.binary)
