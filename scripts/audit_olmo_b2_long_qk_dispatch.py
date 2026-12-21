"""Disambiguate arithmetic dispatch from capture-position cost on real native Q/K GEMMs."""

import argparse
import fcntl
import itertools
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.nn.functional as F

import profile_olmo_b2_long_first_batch as profile
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope
from profile_olmo2_compact_decode import Spans

old = profile.long.old
ROOT = profile.ROOT / "qk_dispatch"
LOCK = ROOT / "protocol.json"
MODES = ("q", "k", "qk", "kq")


def freeze():
    parent = profile.freeze()
    protocol = {"parent_hash": sha256(profile.LOCK), "source_sha256": sha256(__file__),
                "layers_zero_based": list(profile.LAYERS), "modes": list(MODES),
                "rotations": [list(x) for x in itertools.permutations(MODES)], "replays_per_block": 8,
                "scope": "Raw production BF16 F.linear at B2x1280 on native Q layer input, for each checkpoint. "
                         "Compare separately captured Q and K, and the same operations in adjacent Q/K and K/Q "
                         "order. Record direct eager Kineto kernel names with no runtime or weights modifications. "
                         "Exact raw BF16 outputs required against each eager F.linear. "
                         "Shared-load evidence; no deployment gate."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and old.prior.read(LOCK) != protocol:
        raise ValueError("Q/K dispatch protocol changed")
    if not LOCK.exists():
        save(LOCK, protocol)
    return parent, protocol


def raw_graph(hidden, matrices, mode, expected):
    side = torch.cuda.Stream(device=hidden.device)
    caller = torch.cuda.current_stream(hidden.device)
    side.wait_stream(caller)
    spans = Spans(hidden.device)

    def forward():
        values = {}
        for name in mode:
            with spans.mark(name):
                values[name] = F.linear(hidden, matrices[name])
        return values

    with torch.cuda.stream(side):
        for _ in range(2):
            forward()
    caller.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        output = forward()
    graph.replay()
    torch.cuda.synchronize(hidden.device)
    mismatch = {k: profile.bitwise(v, expected[k]) for k, v in output.items()}
    return graph, spans, mismatch


def profiler(hidden, matrix):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True) as view:
        F.linear(hidden, matrix)
        torch.cuda.synchronize(hidden.device)
    return [{"name": e.name, "device_us": e.device_time_total} for e in view.events()
            if str(e.device_type).endswith("CUDA")]


def layer_audit(hidden, matrices, plan):
    expected = {k: F.linear(hidden, m) for k, m in matrices.items()}
    all_graphs = {m: raw_graph(hidden, matrices, m, expected) for m in MODES}
    evidence = {"geometry": {k: list(v.shape) for k, v in matrices.items()},
                "bf16_difference": {k: v[2] for k, v in all_graphs.items()}}
    if any(any(v.values()) for v in evidence["bf16_difference"].values()):
        return evidence
    rounds = []
    for order in plan["rotations"]:
        timings = {}
        for mode in order:
            graph, span, _ = all_graphs[mode]
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(plan["replays_per_block"]):
                graph.replay()
            b.record()
            b.synchronize()
            timings[mode] = span.durations() | {"replay_ms": a.elapsed_time(b) / plan["replays_per_block"]}
        rounds.append(timings)
    evidence["median_ms"] = {m: {k: median(row[m][k] for row in rounds) for k in rounds[0][m]} for m in MODES}
    evidence["eager_kernel"] = {k: profiler(hidden, m) for k, m in matrices.items()}
    evidence["rounds"] = rounds
    return evidence


class WeightScope:
    def __init__(self, weight, compact):
        self.w = weight
        self.model = weight.model
        if compact is not None:
            self.compact = compact


@torch.inference_mode()
def run(parent, protocol, cohort, index):
    path = ROOT / f"{cohort}_gpu{index}.json"
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as desc, patch.object(old, "GPU", index):
        fcntl.flock(desc, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise FileExistsError(path)
        baseline = old.snapshot()
        if baseline["memory.free"] < 22 * 1024 or baseline["name"] != "NVIDIA H100 80GB HBM3":
            raise RuntimeError("A matching H100 with 22 GiB free is required for serial per-weight probes")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        cpu, _ = profile.long.current.tensor_inputs(parent["cases"][cohort], 2, device)
        result = {"protocol_sha256": sha256(LOCK), "gpu_before": baseline, "roles": {}}
        for role in old.ROLES:
            w = profile.long.current.Weight(role, parent["models"][role], device)
            runtime = CompactOlmo3RMSScalarWritePairs(w.model) if role != "teacher" else None
            with olmo_layer_rope(w.model):
                states = profile.hidden_states(WeightScope(w, runtime), cpu)
            measured = {}
            for i, h in states.items():
                attention = w.model.model.layers[i].self_attn
                mats = runtime.pairs[i].weights if runtime is not None else (attention.q_proj.weight, attention.k_proj.weight)
                measured[i] = layer_audit(h, dict(zip("qk", mats, strict=True)), protocol)
                print(role, i + 1, measured[i].get("median_ms"), measured[i].get("eager_kernel"), flush=True)
            result["roles"][role] = measured
            save(path, result)
            del attention, mats, h, w, runtime, states
            torch.cuda.empty_cache()
        result["gpu_after"] = old.snapshot()
        save(path, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run"))
    p.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    p.add_argument("--device", choices=(3, 5, 6), type=int, default=3)
    a = p.parse_args()
    p0, plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if a.action == "run":
        run(p0, plan, a.cohort, a.device)
