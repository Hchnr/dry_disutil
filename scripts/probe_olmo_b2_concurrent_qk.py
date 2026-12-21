"""Verify same-math concurrent Q/K from local graphs to native OLMo requests."""

import argparse
import fcntl
import itertools
import random
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo_b2_padded_k_runtime as previous
import confirm_olmo_b2_shared_pad64_fresh as long
import profile_olmo_b2_long_first_batch as profile
import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_concurrent_prefill import CompactOlmo3ConcurrentPrefillPairs
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

old, current, anchor, prior = previous.old, previous.current, previous.anchor, previous.prior
ROOT = long.ROOT / "exact_concurrent_qk"
LOCK = ROOT / "protocol.json"
LAYERS = (0, 15, 31)
SEED = 202612192041
ROLES = ("teacher", "original", "grouped")


def freeze():
    inherited = long.freeze()
    paths = (Path(__file__), Path("src/drydistill/olmo3_b2_concurrent_prefill.py"), long.LOCK,
             Path(profile.__file__), profile.LOCK, profile.ROOT / "c4_gpu3/result.json",
             profile.ROOT / "pg19_gpu5/result.json")
    initial = [{"kind": "real", "order": list(p + p[::-1])} for p in itertools.permutations(ROLES)]
    rounds = initial * 2 + [{"kind": "sham", "order": list(s)} for s in ("ABBA", "BAAB")] * 2
    random.Random(SEED).shuffle(rounds)
    plan = {"source_sha256": inherited["sources_sha256"] | {str(p): sha256(p) for p in paths},
            "cases": inherited["cases"], "models": inherited["models"], "readiness": inherited["readiness"],
            "policy": inherited["policy"], "local_layers": list(LAYERS), "local_rounds": 16,
            "local_replays_per_round": 8, "minimum_local_median_improvement": 0.04,
            "rounds": rounds, "warmup": initial[:2], "request_upper_limit_percent": 5.,
            "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
            "scope": "Each B2x1280 prefill K GEMM retains original width, weights, strides, backend and "
                     "BF16 policy. Q runs on a CUDA graph auxiliary stream, K remains on the original stream; "
                     "join before same short rank sums, diagonal dots, BF16 carrier, native RMS, and scatter. "
                     "First use three actual layer states in each existing C4 / PG batch to verify both raw "
                     "projections and both restored normalized outputs exactly. Pair isolated full projection "
                     "plus restore captures under shared load for engineering diagnosis only. "
                     "Full request bitwise proof for both cases whether timings improve or not. "
                     "Time complete teacher/original/concurrent requests only if initial and pre-timing "
                     "24-point original low-interference readiness qualify and every local state is faster "
                     "with aggregated median improvement >=4% in both batches. Never use shared full "
                     "request timing for this candidate."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        if plan != current.prior.read(LOCK):
            raise ValueError("Concurrent Q/K protocol changed")
    else:
        save(LOCK, plan)
    return plan


def local_capture(function, device):
    caller = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        for _ in range(2):
            function()
    caller.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = function()
    graph.replay()
    torch.cuda.synchronize(device)
    return graph, result


def equal(left, right):
    return [profile.bitwise(a, b) for a, b in zip(left, right, strict=True)]


def projection_check(base, candidate, hidden, plan):
    native = tuple(F.linear(hidden, w) for w in base.weights)
    expected = base.normalized(hidden)
    _, forked = local_capture(lambda: candidate.thin_projections(hidden), hidden.device)
    graphs, evidence = {}, {"raw_bits_changed": equal(native, forked)}
    for name, pair in (("serial", base), ("overlap", candidate)):
        graph, result = local_capture(lambda p=pair: p.normalized(hidden), hidden.device)
        evidence[f"{name}_normalized_bits_changed"] = equal(expected, result)
        graphs[name] = graph
    evidence["exact"] = not any(x for k, v in evidence.items() if k.endswith("bits_changed") for x in v)
    measurements = []
    for i in range(plan["local_rounds"]):
        order = ("serial", "overlap") if i % 2 == 0 else ("overlap", "serial")
        values = {}
        for name in order:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(plan["local_replays_per_round"]):
                graphs[name].replay()
            b.record()
            b.synchronize()
            values[name] = a.elapsed_time(b) / plan["local_replays_per_round"]
        measurements.append(values)
    evidence["paired_median_relative_ms"] = median(r["overlap"] / r["serial"] - 1 for r in measurements)
    evidence["median_ms"] = {r: median(x[r] for x in measurements) for r in ("serial", "overlap")}
    evidence["measurements"] = measurements
    return evidence


def whole_proof(weight, graphs, cpu, forced):
    result = {r: {} for r in graphs}
    device = weight.model.device
    for case, suffix in (("forced", forced), ("free", None)):
        weight.install(False)
        eager = old.prior.native_trace(weight.model, old.prior.common.upload(cpu, device), suffix)
        weight.install(True)
        for name, graph in graphs.items():
            actual = anchor.trace(graph.model, graph.prefill, graph.decode, cpu, suffix)
            result[name][case] = anchor.parity_trace(eager, actual)
    return result


@torch.inference_mode()
def run(plan, index):
    output = ROOT / f"gpu{index}"
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as descriptor, patch.object(old, "GPU", index):
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(exist_ok=False)
        with patch.object(old, "LOCK", LOCK):
            readiness = old.readiness(output / "readiness.json", plan["readiness"])
        if readiness["minimum_free_mib"] < 22 * 1024 or any(x["name"] != "NVIDIA H100 80GB HBM3" for x in readiness["samples"]):
            raise RuntimeError("Need matched H100 and sufficient memory for isolated exact model proof")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        role = old.ROLES[1]
        w = current.Weight(role, plan["models"][role], device)
        serial = CompactOlmo3RMSScalarWritePairs(w.model)
        concurrent = CompactOlmo3ConcurrentPrefillPairs(w.model)
        cases = {name: current.tensor_inputs(case, 2, device) for name, case in plan["cases"].items()}
        result = {"protocol_sha256": sha256(LOCK), "readiness_eligible": readiness["eligible"],
                  "gpu": index, "processes_initial": old.processes(), "local": {},
                  "physical_parameters": sum(v.numel() for v in w.model.parameters())}
        with olmo_layer_rope(w.model):
            for cohort, (cpu, _) in cases.items():
                evidence = []
                acts = profile.hidden_states(previous.isolated.dispatch.WeightScope(w, serial), cpu)
                for i in plan["local_layers"]:
                    layer = projection_check(serial.pairs[i], concurrent.pairs[i], acts[i], plan)
                    evidence.append({"layer_one_based": i + 1, **layer})
                    print("local", cohort, i + 1, layer["exact"], layer["median_ms"],
                          layer["paired_median_relative_ms"], flush=True)
                del acts
                result["local"][cohort] = evidence
                save(output / "result.json", result)
            local_exact = all(s["exact"] for e in result["local"].values() for s in e)
            local_performance = all(
                all(x["paired_median_relative_ms"] < 0 for x in e)
                and median(sum(row["overlap"] for row in position) / sum(row["serial"] for row in position) - 1
                           for position in zip(*(x["measurements"] for x in e), strict=True))
                <= -plan["minimum_local_median_improvement"]
                for e in result["local"].values()
            )
            result.update(local_bitwise=local_exact, local_latency_gate=local_performance)
            save(output / "result.json", result)
            if not local_exact:
                return
            cpu, suffix = cases["c4"]
            mirror = cpu.flip(0).contiguous().pin_memory()
            graphs = {"original": anchor.HandoffGraph(w, cpu, mirror, plan["policy"], attached=True)}
            with patch.object(anchor, "CompactOlmo3B2Pairs", return_value=concurrent):
                graphs["grouped"] = anchor.HandoffGraph(w, cpu, mirror, plan["policy"], attached=True)
            whole = {k: whole_proof(w, graphs, cpu2, forced) for k, (cpu2, forced) in cases.items()}
            exact = all(current.proof_ok(x, 2, 1280) for c in whole.values() for r in c.values() for x in r.values())
            result["whole_bitwise"] = exact
            result["whole_proof"] = whole
            result["capture"] = {r: g.creation for r, g in graphs.items()}
            save(output / "result.json", result)
            print("whole bitwise", exact, "local latency", local_performance, flush=True)
            if not (readiness["eligible"] and local_performance and exact):
                return
            with patch.object(old, "LOCK", LOCK):
                before_timing = old.readiness(output / "pre_timing_readiness.json", plan["readiness"])
            if not before_timing["eligible"]:
                return
            teacher = current.Weight("teacher", plan["models"]["teacher"], device)
            with olmo_layer_rope(teacher.model):
                graph = anchor.HandoffGraph(teacher, cpu, mirror, plan["policy"], attached=True)
                graphs["teacher"] = graph
                proof = whole["c4"] | whole_proof(teacher, {"teacher": graph}, cpu, suffix)
                if not all(current.proof_ok(x, 2, 1280) for x in proof["teacher"].values()):
                    raise ValueError("Teacher graph no longer reproduces its own native math")
                # The timer uses the original fixed-delivery signature.
                with previous.inherited.process_samples(index, output / "nvml_process_samples.jsonl"):
                    result["low_interference_timing"] = prior.measure(plan, graphs, proof, cpu, suffix, output, index)
                save(output / "result.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--device", choices=(3, 5, 6), type=int, default=6)
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.device)
