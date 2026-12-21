"""Attribute a fixed real 32B decode to FFN and readout with exact-output replays."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_spectral_partition_runtime as spectral
import numpy as np
import torch

from drydistill.compact_gqa_prefill_epilogue import CompactGQAPrefillEpilogue


experiment, resident = spectral.experiment, spectral.resident
ARMS = ("baseline_a", "baseline_b", "ffn_replay", "readout_replay")
ORDERS = tuple(tuple(ARMS[i] for i in order) for order in resident.ORDERS) * 2
SPLIT = (32,)
TRACE_START, TRACE_TOKENS = 4, 3
PREVIOUS = spectral.grouped.REPORT / spectral.ROLE / "parallel_split_reduction"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def freeze(output, devices):
    source = PREVIOUS / "protocol.json"
    previous = experiment.base.read(source)
    case, = previous["cases"]
    if list(map(len, case["ids"])) != [1280, 1280] or previous["steps"] != resident.STEPS:
        raise ValueError("Expected the previously frozen batch-2 C4 case and generation budget")
    package = spectral.PACKAGE / spectral.grouped.first.accepted.MANIFEST
    accepted = spectral.grouped.REPORT / spectral.ROLE / "original_utility/quality_gate_decisions.json"
    plan = {"case": case, "steps": previous["steps"], "devices": list(map(str, devices)),
            "dtype": "BF16", "deterministic": True, "layer_rope": True, "attention": "sdpa",
            "split_after_layer": 32, "orders": ORDERS, "seed": 75221, "draws": 10000,
            "primary": "intertoken_median_ms", "aa_bound_pct": 5,
            "profile_decode_steps_zero_based": list(range(TRACE_START, TRACE_START + TRACE_TOKENS)),
            "scope": "Pure counterfactual on exact output of fixed real requests, with native prefill and KV rules."
                     " Replays are a causal latency isolate, not a deployment implementation.",
            "source_sha256": {str(p): experiment.shared.sha256(p) for p in (
                source, package, accepted, Path(__file__), Path(spectral.__file__),
                Path(resident.__file__), Path("src/drydistill/compact_projection_pair_graph.py"),
                Path("src/drydistill/compact_gqa_prefill_epilogue.py"), Path("src/drydistill/olmo_rope.py"))}}
    lock = output / "protocol.json"
    if lock.exists():
        raise ValueError("Use an unused output directory")
    dump(lock, plan)
    return plan


class OutputTape:
    """Retain only the results of exact calls at each real decode index."""

    def __init__(self, model):
        self.ffn = tuple(layer.mlp for layer in model.model.layers)
        self.readout = (model.lm_head,)
        self.entries = {module: {} for module in (*self.ffn, *self.readout)}
        self.model = model
        self.bytes = 0

    @contextmanager
    def mode(self, which):
        step = -1
        hits = []

        def advance(_module, _args):
            nonlocal step
            step += 1

        def retain(module, _args, result):
            if step <= 0:
                return
            if result.dtype != torch.bfloat16 or step in self.entries[module]:
                raise ValueError("Expected a single BF16 output per module/step")
            record = result.detach().clone()
            self.entries[module][step] = record
            self.bytes += record.numel() * record.element_size()

        def replay(module):
            forward = module.forward

            def run(hidden):
                if step <= 0:
                    return forward(hidden)
                result = self.entries[module][step]
                if result.shape[:-1] != hidden.shape[:-1] or result.device != hidden.device:
                    raise ValueError("Replay does not match this exact forward shape and device")
                hits.append(step)
                return result

            return run

        with ExitStack() as stack:
            handle = self.model.register_forward_pre_hook(advance)
            stack.callback(handle.remove)
            if which == "record":
                for module in self.entries:
                    handle = module.register_forward_hook(retain)
                    stack.callback(handle.remove)
            else:
                modules = {"baseline_a": (), "baseline_b": (), "ffn_replay": self.ffn,
                           "readout_replay": self.readout}[which]
                for module in modules:
                    stack.enter_context(patch.object(module, "forward", replay(module)))
            yield hits


def tag(forward, name):
    def call(*args, **kwargs):
        with torch.profiler.record_function(name):
            return forward(*args, **kwargs)
    return call


def profile(output, model, prefix, expected, runtime, fused, devices):
    with runtime.active(), fused.active(), ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            for module, role in ((layer.self_attn, "attn"), (layer.mlp, "ffn")):
                stack.enter_context(patch.object(module, "forward", tag(module.forward, f"decode/{i}/{role}")))
        for module, role in ((model.model.embed_tokens, "embedding"), (model.lm_head, "readout")):
            stack.enter_context(patch.object(module, "forward", tag(module.forward, f"decode/{role}")))
        current = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        tokens = current.logits[:, -1].argmax(-1, keepdim=True)
        if tokens.flatten().tolist() != expected[0]:
            raise ValueError("Profiled prefill changed the actual first delivery")
        for step in range(1, TRACE_START):
            current = model(input_ids=tokens, past_key_values=current.past_key_values, use_cache=True, logits_to_keep=1)
            tokens = current.logits[:, -1].argmax(-1, keepdim=True)
            if tokens.flatten().tolist() != expected[step]:
                raise ValueError("Profile warmup changed the real delivery")
        resident.synchronize(devices)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profiler:
            for step in range(TRACE_START, TRACE_START + TRACE_TOKENS):
                with torch.profiler.record_function(f"token_step/{step}"):
                    current = model(input_ids=tokens, past_key_values=current.past_key_values, use_cache=True,
                                    logits_to_keep=1)
                    tokens = current.logits[:, -1].argmax(-1, keepdim=True)
                    if tokens.flatten().tolist() != expected[step]:
                        raise ValueError("Trace changed the actual delivery")
            resident.synchronize(devices)
    trace = output / ".decode_trace.json"
    profiler.export_chrome_trace(str(trace))
    raw = trace.read_bytes()
    packed = gzip.compress(raw, compresslevel=6, mtime=0)
    archive = output / "decode_trace.json.gz"
    archive.write_bytes(packed)
    assert gzip.decompress(archive.read_bytes()) == raw
    dump(output / "trace_archive.json", {"file": archive.name, "uncompressed_bytes": len(raw),
                                        "uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
                                        "gzip_bytes": len(packed), "gzip_sha256": hashlib.sha256(packed).hexdigest()})
    trace.unlink()


def summary(rounds, plan):
    rng = np.random.default_rng(plan["seed"])
    metrics = {}
    for name in ("ttft_ms", "request_ms", "intertoken_median_ms", "intertoken_p95_ms"):
        rows = [round_["arms"] for round_ in rounds]

        def compare(arm, reference):
            values = [100 * (r[arm][name] / reference(r) - 1) for r in rows]
            return resident.bootstrap_percent(values, rng, plan["draws"])

        aa = compare("baseline_a", lambda r: r["baseline_b"][name])
        average = lambda r: (r["baseline_a"][name] + r["baseline_b"][name]) / 2
        metrics[name] = {"median_ms": {a: median(r[a][name] for r in rows) for a in ARMS},
                         "baseline_ab_ms": median(average(r) for r in rows), "baseline_aa": aa,
                         "baseline_aa_pass": max(map(abs, aa["ci95_pct"])) <= plan["aa_bound_pct"],
                         "counterfactual_vs_baseline": {a: compare(a, average) for a in ARMS[2:]}}
    return metrics


@torch.inference_mode()
def run(output, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(output, devices)
    package = spectral.PACKAGE
    with patch.object(spectral.grouped.anchors, "AnchoredReadout", spectral.grouped.LocalReadout):
        model = spectral.grouped.anchors.load(package, devices)
    receipt = spectral.previous.control.physical_receipt({"student": model}, devices)
    dump(output / "residency.json", receipt)
    print("Exact student fully resident", flush=True)
    prefix = torch.tensor(plan["case"]["ids"], device=devices[0])
    with experiment.shared.olmo_layer_rope(model):
        runtime = spectral.previous.control.existing.CompactPairPrefill(model, batch=prefix.shape[0])
        fused = CompactGQAPrefillEpilogue(model, runtime)
        tape = OutputTape(model)
        def request(arm, audit=False):
            before = runtime.decode.replays, fused.calls
            with runtime.active(), fused.active(), tape.mode(arm) as hits:
                result = resident.stream(model, prefix, devices, audit=audit)
            calls = (runtime.decode.replays - before[0], fused.calls - before[1], len(hits))
            replay_per_step = {"ffn_replay": len(tape.ffn), "readout_replay": 1}.get(arm, 0)
            if calls != (1472, 64, replay_per_step * (resident.STEPS - 1)):
                raise ValueError(f"Unexpected projection and replay call counts {arm} {calls}")
            result[0]["calls"] = calls
            return result

        native = resident.stream(model, prefix, devices, audit=True)
        recorded = request("record", audit=True)
        parity = {"recorded_vs_native": resident.check_exact(native, recorded)}
        expected = native[0]["delivered"]
        del recorded, native
        baseline = request(ARMS[0], audit=True)
        for arm in ARMS[1:]:
            compared = request(arm, audit=True)
            parity[arm] = resident.check_exact(baseline, compared)
            del compared
        del baseline
        dump(output / "parity.json", {"tape_bytes": tape.bytes, "pairs": parity})
        print("Whole-request audit passed", flush=True)
        rows = []
        for order in ORDERS:
            arms = {}
            for arm in order:
                arms[arm], _ = request(arm)
                if arms[arm]["delivered"] != expected:
                    raise ValueError("Timing request changed a known actual delivered sequence")
            rows.append({"order": order, "arms": arms})
            dump(output / "rounds.json", rows)
            print(len(rows), {a: round(r["intertoken_median_ms"], 2) for a, r in arms.items()}, flush=True)
        dump(output / "result.json", summary(rows, plan))
        profile(output, model, prefix, expected, runtime, fused, devices)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as leases:
        for gpu in (5, 6):
            lease = leases.enter_context((experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device("cuda:5"), torch.device("cuda:6")])
