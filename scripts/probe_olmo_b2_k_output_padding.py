"""Test 64/128-row padding on frozen OLMo compact K projection inputs."""

import argparse
import fcntl
import itertools
from pathlib import Path
from statistics import median
from unittest.mock import patch

import audit_olmo_b2_long_qk_dispatch as dispatch
import torch
import torch.nn.functional as F
from profile_olmo2_compact_decode import Spans

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

profile, old = dispatch.profile, dispatch.old
ROOT = dispatch.ROOT / "output_padding"
LOCK = ROOT / "protocol.json"
ARMS = ("native", "pad64", "pad128")


def freeze():
    parent, _ = dispatch.freeze()
    source = dispatch.ROOT / "c4_gpu3.json"
    plan = {"source_sha256": sha256(__file__), "prior_protocol_sha256": sha256(dispatch.LOCK),
            "prior_result_sha256": sha256(source), "cases": parent["cases"]["c4"],
            "layers": list(profile.LAYERS), "gpu": 3, "replays_per_arm": 8,
            "orders": [list(x) for x in itertools.permutations(ARMS)] * 2,
            "scope": "Derived zero rows only; no checkpoint writes or extra physical parameters. "
                     "Slice original thin K including eight repair rows, make the slice contiguous for the "
                     "unchanged restoration and normalization. Measure padded GEMM alone and full crop. "
                     "Report exact BF16 retained K, repair and full normalized K and Q against the original. "
                     "Native dense kernel is the previously verified same-shape case, no patch on teacher. "
                     "A candidate is eligible for a full model trial only if retained K, eight repair rows, "
                     "and both normalized projections match bitwise on all three layers and complete "
                     "crop has a lower paired median on each. Relative timings are exploratory under shared load."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and old.prior.read(LOCK) != plan:
        raise ValueError("The K output padding protocol changed")
    if not LOCK.exists():
        save(LOCK, plan)
    return parent, plan


def diff(a, b):
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or a.shape != b.shape:
        raise ValueError("Expected equal BF16 output geometries")
    d = (a.float() - b.float()).abs()
    count = int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
    return {"elements": a.numel(), "distinct_bf16": count, "max_abs_delta": float(d.max()),
            "mean_abs_delta": float(d.mean())}


def capture(h, weight, logical_width):
    marks = Spans(h.device)

    def forward():
        with marks.mark("gemm"):
            out = F.linear(h, weight)
        with marks.mark("slice_contiguous"):
            out = out[..., :logical_width].contiguous()
        return out

    side = torch.cuda.Stream(device=h.device)
    caller = torch.cuda.current_stream(h.device)
    side.wait_stream(caller)
    with torch.cuda.stream(side):
        for _ in range(2):
            forward()
    caller.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        out = forward()
    graph.replay()
    torch.cuda.synchronize(h.device)
    return graph, marks, out


def normalized_with_k(pair, h, weight):
    original = F.linear
    query, native = pair.weights
    width = native.shape[0]
    calls = []

    def padded(value, matrix, bias=None):
        if matrix is query:
            calls.append("native_q")
        if matrix is native:
            calls.append("padded_k")
            return original(value, weight, bias)[..., :width].contiguous()
        return original(value, matrix, bias)

    with patch.object(F, "linear", padded):
        output = pair.normalized(h)
    if calls != ["native_q", "padded_k"]:
        raise ValueError("The unchanged Q/K normalization received an unexpected projection")
    return output


def local(h, pair, plan):
    native = pair.weights[1]
    width, embed = native.shape
    matrices = {"native": native}
    for name, align in (("pad64", 64), ("pad128", 128)):
        target = (width + align - 1) // align * align
        matrices[name] = F.pad(native, (0, 0, 0, target - width))
    arms = {a: capture(h, w, width) for a, w in matrices.items()}
    raw = F.linear(h, native)
    if diff(raw, arms["native"][2])["distinct_bf16"]:
        raise ValueError("Native graph did not reproduce eager K bits")
    q, k = pair.normalized(h)
    evidence = {}
    for name, w in matrices.items():
        graph_result = arms[name][2]
        padded_width = w.shape[0]
        keep = pair.active[1]
        q1, k1 = (q, k) if name == "native" else normalized_with_k(pair, h, w)
        bytes_per_row = embed * w.element_size()
        rows = h.shape[0] * h.shape[1]
        evidence[name] = {
            "projection_width": padded_width, "retained_width": keep, "repair_rows": width - keep,
            "bytes": {"derived_padding_only": (padded_width - width) * bytes_per_row,
                      "derived_weight_while_original_resident": 0 if name == "native" else padded_width * bytes_per_row,
                      "extra_gemm_output": (padded_width - width) * rows * w.element_size(),
                      "extra_contiguous_crop": 0 if name == "native" else width * rows * w.element_size()},
            "retained_k": diff(raw[..., :keep], graph_result[..., :keep]),
            "repair_k": diff(raw[..., keep:], graph_result[..., keep:]),
            "normalized_q": diff(q, q1), "normalized_k": diff(k, k1),
            "dispatched": dispatch.profiler(h, w),
        }
    timing = []
    for order in plan["orders"]:
        row = {"order": order}
        for name in order:
            graph, spans, _ = arms[name]
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(plan["replays_per_arm"]):
                graph.replay()
            b.record()
            b.synchronize()
            row[name] = spans.durations() | {"through_crop_ms": a.elapsed_time(b) / plan["replays_per_arm"]}
        timing.append(row)
    for name in ARMS:
        evidence[name]["median_ms"] = {k: median(row[name][k] for row in timing) for k in timing[0][name]}
    return {"original_width": width, "rows": h.shape[0] * h.shape[1], "arms": evidence, "rounds": timing}


@torch.inference_mode()
def run(parent, plan):
    path = ROOT / "result.json"
    index = plan["gpu"]
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as lock, patch.object(old, "GPU", index):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise FileExistsError(path)
        before = old.snapshot()
        if before["memory.free"] < 22 * 1024 or before["name"] != "NVIDIA H100 80GB HBM3":
            raise RuntimeError("Expected matching H100 and 22 GiB free")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        role = old.ROLES[1]
        w = profile.long.current.Weight(role, parent["models"][role], device)
        runtime = CompactOlmo3RMSScalarWritePairs(w.model)
        cpu, _ = profile.long.current.tensor_inputs(plan["cases"], 2, device)
        with olmo_layer_rope(w.model):
            states = profile.hidden_states(dispatch.WeightScope(w, runtime), cpu)
        report = {"protocol_sha256": sha256(LOCK), "physical_parameters": parent["models"][role]["params"],
                  "gpu_before": before, "processes_before": old.processes(), "layers": []}
        for i, h in states.items():
            row = {"layer_one_based": i + 1, **local(h, runtime.pairs[i], plan)}
            report["layers"].append(row)
            save(path, report)
            print(i + 1, {k: (v["projection_width"], v["retained_k"]["distinct_bf16"],
                              v["normalized_k"]["distinct_bf16"], v["median_ms"]["through_crop_ms"])
                          for k, v in row["arms"].items()}, flush=True)
        gates = ("retained_k", "repair_k", "normalized_q", "normalized_k")
        report["admission"] = {
            name: {"bitwise_all": all(not layer["arms"][name][key]["distinct_bf16"]
                                       for layer in report["layers"] for key in gates),
                   "faster_all": all(median(row[name]["through_crop_ms"] - row["native"]["through_crop_ms"]
                                            for row in layer["rounds"]) < 0 for layer in report["layers"])}
            for name in ARMS[1:]
        }
        report["gpu_after"] = old.snapshot()
        report["processes_after"] = old.processes()
        save(path, report)
        print("admission", report["admission"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    args = cli.parse_args()
    parent, plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(parent, plan)
