"""Benchmark split decoder graphs against the exact static-gather 32B path."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import audit_olmo32b_spectral_decode as audit
import bench_olmo32b_static_gather_decode as gather
import numpy as np
from olmo32b_split_decoder_graph import HIDDEN, POSITION, SplitDecoderGraphs
import torch
from transformers.models.olmo3 import modeling_olmo3 as olmo


SOURCE = audit.PREVIOUS.parent / "static_gather_decode" / "protocol.json"
ARMS = ("baseline_a", "baseline_b", "split_decoder")
CYCLE = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*CYCLE, *(tuple(reversed(row)) for row in CYCLE), *CYCLE)


def freeze(folder, devices):
    old = audit.experiment.base.read(SOURCE)
    if list(map(len, old["case"]["ids"])) != [1280, 1280] or old["steps"] != audit.resident.STEPS:
        raise ValueError("C4 B2 1280 with the accepted real output budget is required")
    sources = (SOURCE, Path(__file__), Path(__file__).with_name("olmo32b_split_decoder_graph.py"), Path(olmo.__file__))
    plan = {**old, "devices": list(map(str, devices)), "orders": ORDERS, "seed": 33913, "draws": 10000,
            "scope": "Normal model entry with exact graph replay around the stock dynamic SDPA/KV boundary.",
            "intervention": "Pre-SDPA graph captures compact gather Q/K plus norms/RoPE and V; post-SDPA captures "
                            "O, residuals, norms and the full unchanged MLP. Same per-layer position inputs and cache.",
            "trace_positions": [4, 5, 6], "local_seed": 88913, "primary": "intertoken_median_ms",
            "source_sha256": {**old["source_sha256"], **{
                str(path): audit.experiment.shared.sha256(path) for path in sources}}}
    destination = folder / "protocol.json"
    if destination.exists():
        raise ValueError("Use a new report directory")
    audit.dump(destination, plan)
    return plan


def verify_local(runtime, devices, seed, out):
    generators = {d: torch.Generator(device=d).manual_seed(seed) for d in devices}
    counts = Counter()
    failures = []
    for layer, block in enumerate(runtime.blocks):
        def rand(shape):
            return torch.randn(shape, device=block.device, dtype=block.dtype, generator=generators[block.device])

        hidden, phase, attention = rand(HIDDEN), rand(POSITION), rand(HIDDEN)
        angles = phase.cos(), phase.sin()
        for stage, eager, captured in (
            ("pre", block.before_attention(hidden, *angles), block.before.run(hidden, *angles)),
            ("post", (block.after_attention(hidden, attention),), (block.after.run(hidden, attention),)),
        ):
            for index, (left, right) in enumerate(zip(eager, captured, strict=True)):
                neq = left.contiguous().view(torch.int16) != right.contiguous().view(torch.int16)
                mismatches = int(neq.sum())
                counts[stage] += left.numel()
                if mismatches:
                    failures.append({"layer": layer, "stage": stage, "tensor": index,
                                     "mismatches": mismatches, "max_abs": float((left.float()-right.float()).abs().max())})
    audit.dump(out / "local_bitwise.json", {"elements": dict(counts), "failures": failures})
    if failures:
        raise ValueError("Local graph output failed strict BF16, see local_bitwise.json")


def stat(rows, plan):
    result = {}
    rng = np.random.default_rng(plan["seed"])
    for name in audit.resident.MEASURES:
        observed = [{a: row["arms"][a][name] for a in ARMS} for row in rows]
        control = [(r["baseline_a"] + r["baseline_b"]) / 2 for r in observed]
        aa = audit.resident.bootstrap_percent([100 * (r["baseline_a"]/r["baseline_b"]-1) for r in observed],
                                              rng, plan["draws"])
        candidate = audit.resident.bootstrap_percent(
            [100 * (r["split_decoder"]/base-1) for r, base in zip(observed, control, strict=True)], rng, plan["draws"])
        result[name] = {"baseline_ab_ms": median(control), "median_ms": {a: median(r[a] for r in observed) for a in ARMS},
                        "aa": aa, "aa_pass": max(map(abs, aa["ci95_pct"])) <= plan["aa_bound_pct"],
                        "candidate_vs_baseline": candidate}
    return result


def trace_active(out, model, prefix, activate, expected, steps, devices):
    out.mkdir()
    with activate():
        current = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        tokens = current.logits[:, -1].argmax(-1, keepdim=True)
        for _ in range(1, min(steps)):
            current = model(input_ids=tokens, past_key_values=current.past_key_values, use_cache=True, logits_to_keep=1)
            tokens = current.logits[:, -1].argmax(-1, keepdim=True)
        audit.resident.synchronize(devices)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            for step in steps:
                with torch.profiler.record_function(f"decode_step/{step}"):
                    current = model(input_ids=tokens, past_key_values=current.past_key_values, use_cache=True,
                                    logits_to_keep=1)
                    tokens = current.logits[:, -1].argmax(-1, keepdim=True)
                    if tokens.flatten().tolist() != expected[step]:
                        raise ValueError("Trace changed the audited greedy token")
            audit.resident.synchronize(devices)
    raw = out / ".trace.json"
    prof.export_chrome_trace(str(raw))
    data = raw.read_bytes()
    events = json.loads(data)["traceEvents"]
    rows = []
    for step in steps:
        start, = (e for e in events if e.get("cat") == "user_annotation" and e["name"] == f"decode_step/{step}")
        end = start["ts"] + start["dur"]
        within = [e for e in events if e.get("ph") == "X" and start["ts"] <= e["ts"] < end]
        names = Counter(e["name"] for e in within if e.get("cat") in ("cuda_runtime", "cuda_driver"))
        categories = Counter(e.get("cat","uncategorized") for e in within)
        launches = {e["args"]["correlation"] for e in within if e.get("name") == "cudaGraphLaunch"}
        kernels = [e for e in within if e.get("cat") == "kernel" and e["args"].get("correlation") in launches]
        count_peer = sum(e.get("cat") == "gpu_memcpy" and e["name"].startswith("Memcpy PtoP") for e in within)
        rows.append({"step": step, "profiler_wall_us": start["dur"], "api_counts": dict(names),
                     "event_categories": dict(categories), "graph_kernel_count": len(kernels),
                     "graph_kernel_sum_us": sum(e["dur"] for e in kernels), "peer_copies": count_peer})
    zipped = gzip.compress(data, compresslevel=6, mtime=0)
    assert gzip.decompress(zipped) == data
    (out / "decode_trace.json.gz").write_bytes(zipped)
    audit.dump(out / "trace_summary.json", {"steps": rows, "json_bytes": len(data), "gzip_bytes": len(zipped),
                                           "json_sha256": hashlib.sha256(data).hexdigest(),
                                           "gzip_sha256": hashlib.sha256(zipped).hexdigest()})
    raw.unlink()


@torch.inference_mode()
def run(folder, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(folder, devices)
    begin = perf_counter()
    with patch.object(audit.spectral.grouped.anchors, "AnchoredReadout", audit.spectral.grouped.LocalReadout):
        model = audit.spectral.grouped.anchors.load(audit.spectral.PACKAGE, devices)
    receipt = audit.spectral.previous.control.physical_receipt({"student": model}, devices)
    receipt["strict_load_seconds"] = perf_counter() - begin
    audit.dump(folder / "residency.json", receipt)
    print("Checkpoint resident", flush=True)
    prefix = torch.tensor(plan["case"]["ids"], device=devices[0])
    with audit.experiment.shared.olmo_layer_rope(model):
        baseline = gather.StaticGather(model)
        fused = audit.CompactGQAPrefillEpilogue(model, baseline.runtime)
        before = {str(d): torch.cuda.memory_allocated(d) for d in devices}
        start = perf_counter()
        candidate = SplitDecoderGraphs(model)
        audit.resident.synchronize(devices)
        added = {str(d): torch.cuda.memory_allocated(d)-before[str(d)] for d in devices}
        audit.dump(folder / "setup.json", {"candidate_seconds": perf_counter()-start, "gpu_allocation_delta_bytes": added})
        verify_local(candidate, devices, plan["local_seed"], folder)
        print("Independent Q/K/V and post-attention graph outputs match bitwise", flush=True)

        def active(arm):
            @contextmanager
            def wrapped():
                with baseline.active(), fused.active(), candidate.active() if arm == "split_decoder" else nullcontext():
                    yield
            return wrapped()

        def request(arm, verify=False):
            counters = (baseline.decode.replays, fused.calls, *candidate.calls)
            with active(arm):
                result = audit.resident.stream(model, prefix, devices, audit=verify)
            calls = tuple(a-b for a, b in zip((baseline.decode.replays, fused.calls, *candidate.calls), counters,
                                              strict=True))
            required = (0,64,1472,1472) if arm == "split_decoder" else (1472,64,0,0)
            result[0]["calls"] = calls
            if calls != required:
                audit.dump(folder / "coverage_failure.json", {"arm": arm, "calls": calls, "required": required})
                raise ValueError(f"Unexpected optimized coverage {calls} instead of {required}")
            return result

        native = audit.resident.stream(model, prefix, devices, audit=True)
        baseline_a = request("baseline_a", verify=True)
        parity = {"baseline_a_vs_native": audit.resident.check_exact(native, baseline_a)}
        expected = baseline_a[0]["delivered"]
        del native
        for arm in ARMS[1:]:
            alternate = request(arm, verify=True)
            try:
                parity[arm] = audit.resident.check_exact(baseline_a, alternate)
            except ValueError as error:
                first = next((i for i, (a,b) in enumerate(zip(baseline_a[1][0], alternate[1][0], strict=True))
                              if not a.view(torch.uint8).equal(b.view(torch.uint8))), None)
                audit.dump(folder / "parity_failure.json", {"arm": arm, "error": str(error), "first_logit_step": first})
                raise
            finally:
                del alternate
        del baseline_a
        audit.dump(folder / "parity.json", parity)
        print("Exact full logits/KV/IDs", flush=True)
        rows = []
        for order in ORDERS:
            timing = {}
            for arm in order:
                timing[arm], _ = request(arm)
                if timing[arm]["delivered"] != expected:
                    raise ValueError("A timed request changed an audited token")
            rows.append({"order": order, "arms": timing})
            audit.dump(folder / "rounds.json", rows)
            print(len(rows), {a: round(r["intertoken_median_ms"], 2) for a,r in timing.items()}, flush=True)
        audit.dump(folder / "result.json", stat(rows, plan))
        for name in ("baseline_a", "split_decoder"):
            trace_active(folder/name, model, prefix, lambda: active(name), expected, plan["trace_positions"], devices)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in (5, 6):
            lease = locks.enter_context((audit.experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device("cuda:5"), torch.device("cuda:6")])
