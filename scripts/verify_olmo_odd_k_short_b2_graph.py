"""Verify whole-request and per-replay exactness of the observed short-prefill dispatch."""

import argparse
import fcntl
import gc
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import probe_olmo_odd_k_short_b2_portability as probe
import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

shared = probe.shared
ROOT = probe.ROOT / "request_and_concurrency"
LOCK = ROOT / "protocol.json"
LENGTH = probe.SHAPE[1]


def freeze(derived, binary, argv):
    plan = probe.freeze(derived, binary, argv)
    previous = probe.ROOT / "result.json"
    receipt = json.loads(previous.read_text())
    if receipt["protocol_sha256"] != sha256(probe.LOCK):
        raise ValueError("The measured dispatch does not correspond to the source protocol")
    specs = {str(int(i) - 1): row["short_spec"] for i, row in receipt["dispatch"].items() if row["short_spec"]}
    if len(specs) != 14 or "0" in specs:
        raise ValueError("Only the 14 previously observed compatible layers are in scope")
    for checks in receipt["real_projection_proof"].values():
        for case in checks.values():
            q = case["new_dispatch"]
            if q["raw_kept_different_bits"] or q["raw_tail_different_bits"] or q["normalized_different_bits"]:
                raise ValueError("Every short layer must have passed local exactness before full request use")
    cases = {k: {"length": LENGTH, "requests": [r | {"ids": r["ids"][:LENGTH + 31]} for r in v["requests"]]}
             for k, v in plan["source_requests"].items()}
    sources = (Path(__file__), probe.LOCK, previous)
    frozen = plan | {"sources": plan["sources"] | {str(p): sha256(p) for p in sources},
                     "cases": cases, "short_specs": specs, "native_fallback_layer_zero_based": 0,
                     "policy": shared.freeze(probe.ORIGINAL)["policy"],
                     "scope": "Check identical-weight native eager vs attached short-prefill graph with only "
                              "the 14 shape-verified layers, leaving the unsupported layer native. Three whole "
                              "request sequences per cohort and all full BF16 logits, IDs and occupied KV. "
                              "For the predeclared compatible race layers, independently capture two private pools "
                              "and save a same-stream copy of every replay before that graph can overwrite it. "
                              "Capture device timelines, report any simultaneous intervals and all replay bits. "
                              "No latency comparison under shared load."}
    if LOCK.exists():
        if json.loads(LOCK.read_text()) != frozen:
            raise ValueError("The request and every-replay protocol changed")
    else:
        ROOT.mkdir(exist_ok=True)
        save(LOCK, frozen)
    return frozen


class CountedEngine(shared.bench.SegmentReplay):
    def __init__(self, library):
        super().__init__(library)
        self.calls = Counter()

    def __call__(self, hidden, weight, spec):
        self.calls[spec] += 1
        return super().__call__(hidden, weight, spec)


def replay_every_projection(engine, weight, spec, inputs, layer):
    device = weight.device
    captures = [shared.decode.capture(lambda x=x: engine(x, weight, spec), device) for x in inputs]
    expected = [F.linear(x, weight) for x in inputs]
    outputs = [y.new_empty((probe.N_REPLAYS, *y.shape)) for y in expected]
    streams = [torch.cuda.Stream(device=device) for _ in inputs]
    stream = torch.cuda.current_stream(device)
    for worker in streams:
        worker.wait_stream(stream)
    with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA)) as trace:
        for step in range(probe.N_REPLAYS):
            for worker, (graph, projection), output in zip(streams, captures, outputs, strict=True):
                with torch.cuda.stream(worker):
                    graph.replay()
                    output[step].copy_(projection)
        torch.cuda.synchronize(device)
    trace_path = probe.SCRATCH / f"every_replay_layer{layer}.json"
    trace.export_chrome_trace(str(trace_path))
    events = [e for e in json.loads(trace_path.read_text())["traceEvents"]
              if e.get("cat") == "kernel" and "cutlass" in e["name"].lower()]
    overlap = sum(max(0., min(a["ts"] + a["dur"], b["ts"] + b["dur"]) - max(a["ts"], b["ts"]))
                  for a in events for b in events if a["tid"] < b["tid"])
    return {"two_private_pools": captures[0][0].pool() != captures[1][0].pool(),
            "per_replay_bf16_different_bits": [[shared.matched.bitwise(y, x) for y in history]
                                               for history, x in zip(outputs, expected, strict=True)],
            "kernel_replays": len(events), "kernel_overlap_us": overlap,
            "stream_ids": sorted({e["tid"] for e in events}), "trace_sha256": sha256(trace_path)}


def single_graph_proof(graph, cpu, suffix):
    model, weight = graph.model, graph.w
    mirror = cpu.flip(0).contiguous().pin_memory()
    states = (("forced", cpu, suffix), ("swapped", mirror, suffix.flip(1).contiguous()), ("free", cpu, None))
    prior = shared.long.old.prior
    evidence = {}
    for label, inputs, next_ids in states:
        weight.install(False)
        expected = prior.native_trace(model, prior.common.upload(inputs, model.device), next_ids)
        weight.install(True)
        got = shared.matched.trace(model, graph.prefill, graph.decode, inputs, next_ids)
        evidence[label] = shared.matched.parity_trace(expected, got)
    return all(shared.long.current.proof_ok(x, 2, LENGTH) for x in evidence.values()), evidence


@torch.inference_mode()
def run(plan, binary):
    dev = plan["device"]
    with Path(f"/tmp/dry_disutil_20261218/cuda{dev}.lease").open("r+") as fd, \
            patch.object(shared.long.old, "GPU", dev), patch.object(shared.bench, "SHAPE", probe.SHAPE):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "result.json"
        if path.exists():
            raise FileExistsError(path)
        role = shared.long.old.ROLES[1]
        device = torch.device(f"cuda:{dev}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        student = shared.long.current.Weight(role, plan["models"][role], device)
        specs = {int(i): tuple(spec) for i, spec in plan["short_specs"].items()}
        engine = CountedEngine(binary)
        records = {"protocol_sha256": sha256(LOCK), "cohorts": {}, "every_replay": {},
                   "start": shared.long.old.snapshot()}
        options = {"engine": engine, "dispatch_specs": specs}
        with olmo_layer_rope(student.model), shared.decode.use_signed_rotary_restore(), \
                patch.multiple(shared.Candidate, **options):
            states = {}
            for cohort, case in plan["cases"].items():
                cpu, suffix = shared.long.current.tensor_inputs(case, 2, device)
                mirror = cpu.flip(0).contiguous().pin_memory()
                engine.calls.clear()
                with patch.object(shared.anchor, "CompactOlmo3B2Pairs", shared.Candidate):
                    graph = shared.anchor.HandoffGraph(student, cpu, mirror, plan["policy"], attached=True)
                if set(engine.calls) != set(specs.values()):
                    raise ValueError("The short prefill graph did not call exactly the registered projection widths")
                exact, evidence = single_graph_proof(graph, cpu, suffix)
                records["cohorts"][cohort] = {"exact": exact, "proof": evidence,
                                               "calls_during_capture": {str(k): v for k, v in engine.calls.items()}}
                save(path, records)
                print(cohort, "full request bitwise", exact, flush=True)
                del graph
                gc.collect()
                selected = {i: specs[i] for i in plan["race_layers_zero_based"] if i in specs}
                runtime = shared.bench.REFERENCE(student.model)
                with patch.object(shared.bench, "LAYER_PLAN", selected):
                    states[cohort] = shared.bench.real_states(student, runtime, cpu)
            for i, spec in selected.items():
                detail = replay_every_projection(engine, runtime.pairs[i].weights[1], spec,
                                                 [rows[i] for rows in states.values()], i + 1)
                records["every_replay"][i + 1] = detail
                print("concurrency", i + 1, detail, flush=True)
                save(path, records)
        records["end"] = shared.long.old.snapshot()
        save(path, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    derived, binary, argv = probe.build()
    plan = freeze(derived, binary, argv)
    print("short graph confirmation protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, binary)
