"""Separate compact K output-stride dispatch from BF16 reduction error."""

import argparse
import fcntl
import itertools
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

import confirm_olmo_b2_shared_pad64_fresh as fresh
import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

prior = fresh.padded.isolated
dispatch, old = prior.dispatch, fresh.old
ROOT = fresh.ROOT / "k_reduction_policy"
LOCK = ROOT / "protocol.json"
BASE = (True, True, "default")
MODES = {"native": (False, BASE), "native_full_acc": (False, (False, True, "default")),
         "pad64": (True, BASE), "pad64_full_acc": (True, (False, True, "default")),
         "pad64_lt": (True, (True, True, "cublaslt")), "pad64_lt_no_split": (True, (False, False, "cublaslt"))}
CANDIDATES = ("pad64_full_acc", "pad64_lt_no_split")
LAYERS = (0, 15, 31)
REFERENCE_ROWS = 32


@contextmanager
def settings(policy):
    reduced, split, library = policy
    previous = torch._C._get_cublas_allow_bf16_reduced_precision_reduction()
    prev_library = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced, split
    torch.backends.cuda.preferred_blas_library(library)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
        torch.backends.cuda.preferred_blas_library(prev_library)


def freeze():
    original = fresh.freeze()
    sources = (Path(__file__), fresh.LOCK, Path(fresh.__file__), prior.LOCK,
               prior.ROOT / "result.json", Path("src/drydistill/olmo3_b2_rms_scalar_write.py"))
    plan = {"source_sha256": {str(p): sha256(p) for p in sources},
            "parent_models": original["models"], "cases": original["cases"],
            "candidate_modes": list(CANDIDATES), "mode_parameters": {r: [b, list(p)] for r, (b, p) in MODES.items()},
            "layers": list(LAYERS), "reference_rows": REFERENCE_ROWS,
            "local_rounds": 12, "replays_per_round": 8,
            "scope": "Fixed 3 layers x two existing real B2x1280 input batches for mechanism. "
                     "Keep arrays, logical retained and repair rows, alignment, and native RMS unchanged, "
                     "modify only reduction preference and BLAS library around K F.linear. "
                     "Compute FP64 reference for every 80th row (32 rows per layer) then round to BF16. "
                     "Test how much of the raw and normalized-pad squared error can be removed by even a "
                     "row-specific oracle gain. No held-out performance claim. A candidate must retain "
                     "padded-kernel throughput within 10% of Pad64 and reduce BF16 K normalized squared "
                     "error at least 25% on all six layer/input states before a full request experiment."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and old.prior.read(LOCK) != plan:
        raise ValueError("Reduction policy protocol changed")
    if not LOCK.exists():
        save(LOCK, plan)
    return plan


def capture(h, w, policy):
    device = h.device
    side, caller = torch.cuda.Stream(device=device), torch.cuda.current_stream(device)
    side.wait_stream(caller)
    with settings(policy), torch.cuda.stream(side):
        F.linear(h, w)
    caller.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with settings(policy), torch.cuda.graph(graph, stream=side):
        output = F.linear(h, w)
    graph.replay()
    torch.cuda.synchronize(device)
    return graph, output


def normalized(h, pair, matrix, policy):
    plain = F.linear
    logical_weight = pair.weights[1]

    def run(x, w, bias=None):
        if w is not logical_weight:
            return plain(x, w, bias)
        with settings(policy):
            return plain(x, matrix, bias)[..., :logical_weight.shape[0]].contiguous()

    with patch.object(F, "linear", run):
        return pair.normalized(h)[1]


def error(reference, value):
    if reference.shape != value.shape or reference.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        raise ValueError("Expected same-shape BF16 outputs")
    delta = reference.float() - value.float()
    ref2 = reference.float().square().sum()
    delta2 = delta.square().sum()
    return {"bits_changed": int((reference.view(torch.int16) != value.view(torch.int16)).count_nonzero()),
            "elements": reference.numel(), "max_abs": float(delta.abs().max()),
            "squared_rel": float(delta2 / ref2), "squared_absolute": float(delta2)}


def oracle_gain(reference, candidate):
    a, b = reference.float(), candidate.float()
    alpha = (a * b).sum(-1, keepdim=True) / b.square().sum(-1, keepdim=True).clamp_min(1e-25)
    raw = (a - b).square().sum()
    adjusted = (a - alpha * b).square().sum()
    return {"oracle_fraction_of_squared_error_removed": float(1 - adjusted / raw.clamp_min(1e-25)),
            "p95_abs_scale_deviation": float((alpha - 1).abs().quantile(.95))}


def precision_samples(h, native):
    points = torch.arange(REFERENCE_ROWS, device=h.device) * (h.shape[0] * h.shape[1] // REFERENCE_ROWS)
    x = h.flatten(0, 1).index_select(0, points).double()
    return points, (x @ native.double().T).to(torch.bfloat16)


def paired_times(arms, plan):
    active = tuple(arms)
    rows = []
    orders = list(itertools.islice(itertools.cycle((active, active[::-1])), plan["local_rounds"]))
    for order in orders:
        record = {}
        for name in order:
            graph = arms[name][0]
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(plan["replays_per_round"]):
                graph.replay()
            b.record()
            b.synchronize()
            record[name] = a.elapsed_time(b) / plan["replays_per_round"]
        rows.append(record)
    return rows


def layer_probe(hidden, pair, plan):
    native = pair.weights[1]
    width = native.shape[0]
    padded = F.pad(native, (0, 0, 0, -width % 64))
    keep = pair.active[1]
    rows, exact = precision_samples(hidden, native)
    arms, evidence = {}, {}
    for name, (pad, policy) in MODES.items():
        w = padded if pad else native
        try:
            graph, output = capture(hidden, w, policy)
            x = output[..., :width]
            q = normalized(hidden, pair, w, policy)
            with settings(policy):
                kernels = dispatch.profiler(hidden, w)
        except RuntimeError as reason:
            evidence[name] = {"unavailable": str(reason)}
            continue
        arms[name] = graph, x.contiguous(), q
        if name == "native":
            reference, normalized_ref = arms[name][1:]
        current = arms[name][1]
        evidence[name] = {"raw_retained": error(reference[..., :keep], current[..., :keep]),
                          "raw_repair": error(reference[..., keep:], current[..., keep:]),
                          "normalized_k": error(normalized_ref, q),
                          "vs_fp64_then_bf16": error(exact, current.flatten(0, 1).index_select(0, rows)),
                          "vs_default_pad_after_rms": error(arms["pad64"][2], q) if "pad64" in arms else None,
                          "dispatch": kernels}
        if name == "pad64":
            evidence[name]["oracle_per_row_gain"] = oracle_gain(normalized_ref, q)
    timings = paired_times(arms, plan)
    for name in arms:
        evidence[name]["gemm_median_ms"] = median(r[name] for r in timings)
    for name in CANDIDATES:
        if "unavailable" in evidence[name]:
            continue
        native_error = evidence["pad64"]["normalized_k"]["squared_absolute"]
        performance = median(r[name] / r["pad64"] - 1 for r in timings)
        reduction = 1 - evidence[name]["normalized_k"]["squared_absolute"] / native_error
        evidence[name]["comparison"] = {"fraction_squared_error_reduced": reduction,
                                         "paired_median_latency_change": performance,
                                         "local_qualifies": performance <= .10 and reduction >= .25}
    return {"logical_k": width, "padded_k": padded.shape[0], "raw_ms": timings, "arms": evidence}


@torch.inference_mode()
def run(plan, cohort, index):
    output = ROOT / f"{cohort}_gpu{index}.json"
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as lock, patch.object(old, "GPU", index):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        device = torch.device(f"cuda:{index}")
        status = old.snapshot()
        if status["name"] != "NVIDIA H100 80GB HBM3" or status["memory.free"] < 22 * 1024:
            raise RuntimeError("Need the original H100 device and at least 22 GiB free")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        role = old.ROLES[1]
        w = fresh.current.Weight(role, plan["parent_models"][role], device)
        runtime = CompactOlmo3RMSScalarWritePairs(w.model)
        cpu, _ = fresh.current.tensor_inputs(plan["cases"][cohort], 2, device)
        with olmo_layer_rope(w.model), settings(BASE):
            states = dispatch.profile.hidden_states(dispatch.WeightScope(w, runtime), cpu)
        record = {"protocol_sha256": sha256(LOCK), "gpu_before": status, "cohort": cohort, "layers": []}
        for layer, hidden in states.items():
            evidence = layer_probe(hidden, runtime.pairs[layer], plan)
            record["layers"].append({"layer_one_based": layer + 1, **evidence})
            save(output, record)
            print(layer + 1, {k: (x["normalized_k"]["bits_changed"], x["vs_fp64_then_bf16"]["bits_changed"],
                                  x["gemm_median_ms"]) if "unavailable" not in x else x["unavailable"]
                              for k, x in evidence["arms"].items()}, flush=True)
        record["gpu_after"] = old.snapshot()
        save(output, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    cli.add_argument("--device", choices=(3, 5, 6), type=int, default=3)
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.cohort, args.device)
