"""Replace deterministic compact-Q/K scatter with an exact static gather at decode."""

import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
import fcntl
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import audit_olmo32b_spectral_decode as audit
import numpy as np
import summarize_olmo32b_decode_trace as trace
import torch
from torch.nn import functional as F

from drydistill.compact_projection_prefill import _restore_rows


ARMS = ("baseline_a", "baseline_b", "gather")
BASE_ORDERS = (ARMS, ARMS[1:] + ARMS[:1], ARMS[2:] + ARMS[:2])
ORDERS = (*BASE_ORDERS, *(tuple(reversed(order)) for order in BASE_ORDERS), *BASE_ORDERS)
FIXED_SHAPE = (2, 1, 5120)
SOURCE = audit.PREVIOUS.parent / "hot_decode_attribution" / "protocol.json"


class Restore:
    def __init__(self, module):
        self.module = module
        self.original = module.forward
        keep = module.keep.detach().cpu().tolist()
        size = module.out_features
        slot = module.energy_slot
        if (size not in (5120, 1024) or module.weight.shape[1] != FIXED_SHAPE[-1] or
                module.weight.dtype != torch.bfloat16 or module.rank != (17 if module.diagonal else 16) or
                len(keep) + module.rank != len(module.weight) or keep != sorted(set(keep)) or
                not keep or keep[0] < 0 or keep[-1] >= size or not 0 <= slot < size or slot in keep):
            raise ValueError("Unknown indices or carrier layout for this frozen compact projection")
        inverse = [-1] * size
        for src, dst in enumerate(keep):
            inverse[dst] = src
        self.inverse = torch.tensor(inverse, device=module.weight.device, dtype=torch.int32)
        self.active = len(keep)
        self.slot = slot
        self.size = size

    def forward(self, hidden):
        module = self.module
        if (tuple(hidden.shape) != FIXED_SHAPE or not hidden.is_contiguous() or
                hidden.dtype != module.weight.dtype or hidden.device != module.weight.device):
            return self.original(hidden)
        thin = F.linear(hidden, module.weight[:-1] if module.diagonal else module.weight)
        energy = thin[..., self.active:].float().square().sum(-1)
        if module.diagonal:
            energy = energy + hidden.float().square() @ module.weight[-1].float().square()
        carrier = energy.sqrt().to(thin.dtype)
        output = thin.new_empty((*FIXED_SHAPE[:-1], self.size))
        block = 512
        with torch.cuda.device(hidden.device):
            _restore_rows[(FIXED_SHAPE[0] * self.size // block,)](
                thin, self.inverse, carrier, output, FIXED_SHAPE[0], thin.shape[-1], self.slot,
                self.size, True, block,
            )
        return output


class StaticGather:
    def __init__(self, model):
        layers = model.model.layers
        self.entries = [Restore(getattr(layer.self_attn, f"{side}_proj"))
                        for layer in layers for side in ("q", "k")]
        if len(self.entries) != 128:
            raise ValueError("Expected the frozen 64-layer topology")
        self.bytes = sum(entry.inverse.numel() * entry.inverse.element_size() for entry in self.entries)
        with self.projections():
            self.runtime = audit.spectral.previous.control.existing.CompactPairPrefill(model, batch=FIXED_SHAPE[0])
        self.decode = self.runtime.decode

    @contextmanager
    def projections(self):
        with ExitStack() as stack:
            for entry in self.entries:
                stack.enter_context(patch.object(entry.module, "forward", entry.forward))
            yield

    @contextmanager
    def active(self):
        with self.projections(), self.runtime.active():
            yield


def freeze(output, devices):
    old = audit.experiment.base.read(SOURCE)
    if list(map(len, old["case"]["ids"])) != [1280, 1280] or old["steps"] != audit.resident.STEPS:
        raise ValueError("Expected the qualified C4 B2 1280 case")
    plan = {**old, "devices": list(map(str, devices)), "orders": ORDERS, "seed": 73367, "draws": 10000,
            "intervention": "Only single-token Q/K writeback: fixed gather instead of zero, deterministic scatter and carrier store.",
            "fixed_shape": FIXED_SHAPE, "local_random_seed": 79013, "primary": "intertoken_median_ms",
            "source_sha256": {**old["source_sha256"], **{
                str(path): audit.experiment.shared.sha256(path) for path in (
                    SOURCE, Path(__file__), Path(trace.__file__), Path("src/drydistill/compact_projection_prefill.py"))}}}
    lock = output / "protocol.json"
    if lock.exists():
        raise ValueError("Use a fresh output directory")
    audit.dump(lock, plan)
    return plan


def hidden_frame(model, prefix, baseline, fused):
    captures = {}

    def collect(i, _module, args):
        (x,) = args
        if tuple(x.shape) != FIXED_SHAPE or i in captures:
            raise ValueError("Expected exactly one real contiguous decode input per layer")
        captures[i] = x.detach().clone()

    with baseline.active(), fused.active():
        current = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        token = current.logits[:, -1].argmax(-1, keepdim=True)
        with ExitStack() as hooks:
            for i, pair in enumerate(baseline.decode.pairs):
                handle = pair.q.register_forward_pre_hook(partial(collect, i))
                hooks.callback(handle.remove)
            model(input_ids=token, past_key_values=current.past_key_values, use_cache=True, logits_to_keep=1)
    return [captures[i] for i in range(64)]


def verify_local(frames, baseline, candidate, plan, devices):
    references = [p.replays[0] for p in baseline.decode.pairs]
    changes = [p.replays[0] for p in candidate.decode.pairs]
    generators = {d: torch.Generator(device=d).manual_seed(plan["local_random_seed"]) for d in devices}
    counts = {"real": 0, "random": 0}
    for depth, (actual, native, alternative) in enumerate(zip(frames, references, changes, strict=True)):
        sample = torch.randn(actual.shape, device=actual.device, dtype=actual.dtype, generator=generators[actual.device])
        for name, hidden in (("real", actual), ("random", sample)):
            for side, (a, b) in enumerate(zip(native.run(hidden), alternative.run(hidden), strict=True)):
                if not a.view(torch.uint8).equal(b.view(torch.uint8)):
                    raise ValueError(f"QK projection parity failed at layer {depth}, side {side}, input {name}")
                counts[name] += a.numel()

    def measure(graphs, device):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(device):
            start.record()
            for hidden, graph in zip(frames, graphs, strict=True):
                if hidden.device == device:
                    graph.run(hidden)
            end.record()
            end.synchronize()
        return start.elapsed_time(end)

    rows = []
    for index in range(12):
        paths = (("scatter", references), ("gather", changes))
        if index % 2:
            paths = paths[::-1]
        rows.append({role: {str(d): measure(graphs, d) for d in devices} for role, graphs in paths})
    timing = {role: {str(d): median(r[role][str(d)] for r in rows) for d in devices}
              for role in ("scatter", "gather")}
    return {"bitwise_bf16_elements": counts, "projections": len(candidate.entries),
            "static_mapping_bytes": candidate.bytes, "graph_rounds_ms": rows, "graph_median_ms": timing}


def summarize(rounds, plan):
    rng = np.random.default_rng(plan["seed"])
    saved = {}
    for key in ("ttft_ms", "request_ms", "intertoken_median_ms", "intertoken_p95_ms"):
        rows = [item["arms"] for item in rounds]
        ab = [(r["baseline_a"][key] + r["baseline_b"][key]) / 2 for r in rows]
        aa = [100 * (r["baseline_a"][key] / r["baseline_b"][key] - 1) for r in rows]
        change = [100 * (r["gather"][key] / base - 1) for r, base in zip(rows, ab, strict=True)]
        amp = audit.resident.bootstrap_percent(aa, rng, plan["draws"])
        saved[key] = {"median_ms": {a: median(r[a][key] for r in rows) for a in ARMS}, "baseline_ab_ms": median(ab),
                      "aa": amp, "aa_pass": max(map(abs, amp["ci95_pct"])) <= plan["aa_bound_pct"],
                      "gather_vs_baseline": audit.resident.bootstrap_percent(change, rng, plan["draws"])}
    return saved


@torch.inference_mode()
def run(output, devices):
    torch.cuda.set_device(devices[0])
    if any(torch.cuda.get_device_capability(device) != (9, 0) for device in devices):
        raise ValueError("This audited shape and CUDA graph require H100 SM90 cards")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(output, devices)
    loading = perf_counter()
    with patch.object(audit.spectral.grouped.anchors, "AnchoredReadout", audit.spectral.grouped.LocalReadout):
        model = audit.spectral.grouped.anchors.load(audit.spectral.PACKAGE, devices)
    receipt = audit.spectral.previous.control.physical_receipt({"student": model}, devices)
    receipt["strict_load_seconds"] = perf_counter() - loading
    audit.dump(output / "residency.json", receipt)
    print("Checkpoint resident", flush=True)
    prefix = torch.tensor(plan["case"]["ids"], device=devices[0])
    with audit.experiment.shared.olmo_layer_rope(model):
        baseline = audit.spectral.previous.control.existing.CompactPairPrefill(model, batch=FIXED_SHAPE[0])
        start = perf_counter()
        candidate = StaticGather(model)
        audit.resident.synchronize(devices)
        preparation_seconds = perf_counter() - start
        fused = audit.CompactGQAPrefillEpilogue(model, baseline)
        frames = hidden_frame(model, prefix, baseline, fused)
        qualified = verify_local(frames, baseline, candidate, plan, devices)
        qualified["setup_seconds"] = preparation_seconds
        audit.dump(output / "projection_admission.json", qualified)
        print("All local exact writebacks passed", qualified["graph_median_ms"], flush=True)
        del frames

        def request(arm, verify=False):
            runtime = candidate if arm == "gather" else baseline
            before = runtime.decode.replays, fused.calls
            with runtime.active(), fused.active():
                result = audit.resident.stream(model, prefix, devices, audit=verify)
            count = runtime.decode.replays - before[0], fused.calls - before[1]
            if count != (1472, 64):
                raise ValueError(f"Unexpected decode/prefill path calls in {arm}: {count}")
            result[0]["calls"] = count
            return result

        native = audit.resident.stream(model, prefix, devices, audit=True)
        reference = request("baseline_a", verify=True)
        parity = {"baseline_a_vs_native": audit.resident.check_exact(native, reference)}
        expected = reference[0]["delivered"]
        del native
        for arm in ARMS[1:]:
            comparison = request(arm, verify=True)
            parity[arm] = audit.resident.check_exact(reference, comparison)
            del comparison
        del reference
        audit.dump(output / "parity.json", parity)
        print("Complete BF16 logits, KV and delivered IDs verified", flush=True)
        rounds = []
        for order in ORDERS:
            results = {}
            for arm in order:
                results[arm], _ = request(arm)
                if results[arm]["delivered"] != expected:
                    raise ValueError("A timed request changed an audited token")
            rounds.append({"order": order, "arms": results})
            audit.dump(output / "rounds.json", rounds)
            print(len(rounds), {a: round(r["intertoken_median_ms"], 2) for a, r in results.items()}, flush=True)
        audit.dump(output / "result.json", summarize(rounds, plan))
        for name, runtime in (("scatter", baseline), ("gather", candidate)):
            folder = output / name
            folder.mkdir()
            audit.profile(folder, model, prefix, expected, runtime, fused, devices)
            audit.dump(folder / "trace_summary.json", trace.summarize(folder / "decode_trace.json.gz"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in (5, 6):
            handle = locks.enter_context((audit.experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device("cuda:5"), torch.device("cuda:6")])
