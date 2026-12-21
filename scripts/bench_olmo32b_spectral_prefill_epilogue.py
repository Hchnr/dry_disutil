"""Paired spectral-32B runtime comparison with detailed exact Q/K prefill attribution."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_spectral_partition_runtime as spectral
import torch
import torch.nn.functional as F

from drydistill.compact_gqa_prefill_epilogue import CompactGQAPrefillEpilogue
from drydistill.compact_gqa_prefill_norm import CompactGQAPrefillNorm, _restore_pair


old = spectral.previous
resident, experiment = spectral.resident, spectral.experiment
ARMS = old.ARMS
REPORT_SOURCE = spectral.grouped.REPORT / spectral.ROLE / "deterministic_runtime/protocol.json"


def freeze(output, devices):
    source = experiment.base.read(REPORT_SOURCE)
    plan = {**source, "devices": list(map(str, devices)), "profile_repeats": 3,
            "reference": "accepted compact RMS writeback (no extra embedding graph)",
            "candidate": "unchanged exact native GEMM/mean, fused carrier preparation and RMS writeback",
            "prior_pitch_probe": "physical output stride only, no cases used for model selection",
            "source_sha256": {str(p): experiment.shared.sha256(p) for p in (
                Path(__file__), REPORT_SOURCE, Path(spectral.__file__),
                spectral.PACKAGE / spectral.grouped.first.accepted.MANIFEST,
                Path("src/drydistill/compact_gqa_prefill_norm.py"),
                Path("src/drydistill/compact_gqa_prefill_epilogue.py"))}}
    path = output / "protocol.json"
    if path.exists() and experiment.base.read(path) != plan:
        raise ValueError("The spectral epilogue benchmark is already frozen")
    experiment.shared.save(path, plan)
    return plan


@contextmanager
def route(arm, runtime, baseline, epilogue):
    with ExitStack() as stack:
        if arm in ARMS[-2:]:
            stack.enter_context(runtime.active())
            stack.enter_context((epilogue if arm == ARMS[-1] else baseline).active())
        yield


class Marks:
    def __init__(self, device):
        self.device = device
        self.events = {}

    @contextmanager
    def mark(self, name):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream(self.device)
        start.record(stream)
        try:
            yield
        finally:
            end.record(stream)
            self.events[name] = start, end

    def times(self):
        return {name: start.elapsed_time(end) for name, (start, end) in self.events.items()}


def mark_reference(pair, hidden, trace):
    sides = pair.sides
    with trace.mark("q_gemm"):
        q = F.linear(hidden, sides[0].module.weight[:-1])
    with trace.mark("k_gemm"):
        k = F.linear(hidden, sides[1].module.weight)
    with trace.mark("carrier_reduction"):
        square = hidden.float().square()
        carrier = []
        for p, side in zip((q, k), sides, strict=True):
            energy = p[..., side.active:].float().square().sum(-1)
            if side.diagonal is not None:
                energy = energy + square @ side.diagonal
            carrier.append(energy.sqrt().to(hidden.dtype))
    del square
    shapes = tuple((*hidden.shape[:-1], w) for w in pair.widths)
    squares = tuple(hidden.new_empty(shape, dtype=torch.float32) for shape in shapes)
    output = tuple(hidden.new_empty(shape) for shape in shapes)
    args = (q, k, *(s.inverse for s in sides), *carrier)
    tail = (q.shape[-1], k.shape[-1], *(s.module.energy_slot for s in sides))
    block = 512
    rows = hidden.shape[0] * hidden.shape[1]
    q_tiles, tiles = rows * pair.widths[0] // block, rows * sum(pair.widths) // block
    gains = tuple(norm.weight for norm in pair.norms)
    with torch.cuda.device(hidden.device):
        with trace.mark("restore_square"):
            _restore_pair[(tiles,)](*args, *carrier, *gains, *squares, q_tiles, *tail,
                                    *pair.widths, block, False, enable_fp_fusion=False)
        with trace.mark("rms_mean"):
            rms = tuple((x.mean(-1, keepdim=True) + n.variance_epsilon).rsqrt()
                        for x, n in zip(squares, pair.norms, strict=True))
        with trace.mark("norm_writeback"):
            _restore_pair[(tiles,)](*args, *rms, *gains, *output, q_tiles, *tail,
                                    *pair.widths, block, True, enable_fp_fusion=False)
    return output


def mark_forward(mark, method, name):
    def forward(*args, **kwargs):
        with mark.mark(name):
            return method(*args, **kwargs)
    return forward


def profile_first(arm, model, prefix, expected, devices, runtime, baseline, epilogue):
    marks = [Marks(block.self_attn.q_proj.weight.device) for block in model.model.layers]
    with route(arm, runtime, baseline, epilogue), ExitStack() as stack:
        if arm == "teacher_a":
            for layer, mark in zip(model.model.layers, marks, strict=True):
                for node in ("q_proj", "k_proj", "q_norm", "k_norm"):
                    module = getattr(layer.self_attn, node)
                    stack.enter_context(patch.object(module, "forward", mark_forward(mark, module.forward, node)))
        elif arm == ARMS[-2]:
            for pair, mark in zip(baseline.pairs, marks, strict=True):
                def forward(hidden, pair=pair, mark=mark):
                    return mark_reference(pair, hidden, mark)
                stack.enter_context(patch.object(pair, "normalize", forward))
        else:
            for pair, mark in zip(epilogue.pairs, marks, strict=True):
                stack.enter_context(patch.object(pair, "trace", mark))
        result = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        if result.logits[:, -1].argmax(-1).tolist() != expected:
            raise ValueError("Tracing changed the verified first delivery")
        resident.synchronize(devices)
    by_layer = [mark.times() for mark in marks]
    return {"by_layer": by_layer, "sum": {k: sum(row[k] for row in by_layer) for k in by_layer[0]}}


def benchmark(case, folder, devices, models, plan):
    target = folder / case["name"]
    target.mkdir(exist_ok=True)
    prefix = torch.tensor(case["ids"], device=devices[0])
    runtime = old.control.existing.CompactPairPrefill(models["student"], batch=prefix.shape[0])
    baseline = CompactGQAPrefillNorm(models["student"], runtime)
    epilogue = CompactGQAPrefillEpilogue(models["student"], runtime)

    def request(arm, audit=False):
        model = models[arm.split("_", 1)[0]]
        counters = runtime.decode.replays, baseline.calls, epilogue.calls
        with route(arm, runtime, baseline, epilogue):
            result = resident.stream(model, prefix, devices, audit=audit)
        after = runtime.decode.replays, baseline.calls, epilogue.calls
        counts = tuple(end-start for start, end in zip(counters, after, strict=True))
        expected = (1472 if arm in ARMS[-2:] else 0, 64 if arm == ARMS[-2] else 0, 64 if arm == ARMS[-1] else 0)
        if counts != expected:
            raise ValueError(f"Unexpected path coverage in {arm}: {counts}")
        result[0]["actual_path_calls"] = counts
        return result

    proofs = {}
    ids = {}
    error = None
    for first, others in (("teacher_a", ("teacher_b",)), ("student_native", ARMS[-2:])):
        reference = request(first, audit=True)
        ids[first] = reference[0]["delivered"]
        for arm in others:
            test = request(arm, audit=True)
            try:
                proofs[arm] = resident.check_exact(reference, test)
                ids[arm] = reference[0]["delivered"]
            except ValueError as failure:
                if arm != ARMS[-1]:
                    raise
                error = str(failure)
            del test
        del reference
        experiment.shared.save(target / "parity.json", proofs)
    if error is None:
        print(case["name"], "all BF16 parity gates passed", flush=True)
        rows = []
        for order in plan["orders"]:
            result = {}
            for arm in order:
                result[arm], _ = request(arm)
                if result[arm]["delivered"] != ids[arm]:
                    raise ValueError(f"The timed request changed the verified sequence in {arm}")
            rows.append({"order": order, "results": result})
            experiment.shared.save(target / "rounds.json", rows)
            print(case["name"], len(rows), {a: round(r["ttft_ms"], 2) for a, r in result.items()}, flush=True)
        summary = old.stats(rows, plan["bootstrap_seed"])
    else:
        print(case["name"], "candidate rejected before timing", error, flush=True)
        summary = {"parity_failed": error}
    experiment.shared.save(target / "result.json", summary)
    arms = ("teacher_a", ARMS[-2]) if error else ("teacher_a", *ARMS[-2:])
    profiles = []
    for i in range(plan["profile_repeats"]):
        record = {}
        offset = i % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            model = models[arm.split("_", 1)[0]]
            record[arm] = profile_first(arm, model, prefix, ids[arm][0], devices, runtime, baseline, epilogue)
        profiles.append(record)
    experiment.shared.save(target / "qk_stage_profile.json", profiles)
    return summary


@torch.inference_mode()
def run(folder, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(folder, devices)
    with patch.object(resident, "SPLIT", (32,)):
        teacher = resident.allocate(experiment.base.SOURCE, devices)
    with patch.object(spectral.grouped.anchors, "AnchoredReadout", spectral.grouped.LocalReadout):
        student = spectral.grouped.anchors.load(spectral.PACKAGE, devices)
    models = {"teacher": teacher, "student": student}
    experiment.shared.save(folder / "residency.json", old.control.physical_receipt(models, devices))
    with experiment.shared.olmo_layer_rope(teacher), experiment.shared.olmo_layer_rope(student):
        output = {}
        for case in plan["cases"]:
            output[case["name"]] = benchmark(case, folder, devices, models, plan)
            experiment.shared.save(folder / "result.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as handles:
        for gpu in (5, 6):
            f = handles.enter_context((experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device("cuda:5"), torch.device("cuda:6")])
