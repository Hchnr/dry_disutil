"""Measure exact shared-mask inference with paired dense and signed caches."""

import argparse
import fcntl
import os
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_folded_masked_sdpa as previous
import numpy as np
import torch
from olmo32b_folded_masked_sdpa import FoldedSlidingAttention, folded_masked_sdpa
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from olmo32b_shared_sliding_bias import SharedSlidingBias, efficient_masked_sdpa, prepare_bias
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile
from transformers.cache_utils import DynamicCache

base, graph, shared, native = previous.base, previous.graph, previous.shared, previous.native
signed = previous.previous.signed
OUT = previous.OUT / "shared_sliding_bias"
ARMS = ("folded_dense_a", "folded_dense_b", "folded_signed", "bias_signed", "graph_signed", "graph_dense")
CYCLE = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*CYCLE, *(tuple(reversed(row)) for row in CYCLE))
PRIMARY = previous.PRIMARY
PAIRINGS = (
    ("folded_dense_a", "folded_dense_b"), ("folded_signed", "folded_dense"),
    ("bias_signed", "folded_signed"), ("graph_signed", "bias_signed"),
    ("graph_signed", "folded_signed"), ("graph_signed", "folded_dense"),
    ("graph_dense", "folded_dense"), ("graph_signed", "graph_dense"),
)


def freeze(out, device):
    report = previous.OUT
    protocol = base.read(report / "protocol.json")
    proof = base.read(report / "outcome.json")
    if (not proof["all_shapes_exact"] or proof["physical_parameters"] != graph.release.TARGET
            or any(shared.sha256(report / part) != digest for part, digest in proof["pins"].items())):
        raise ValueError("The previous qualified run must be unchanged")
    sources = (Path(__file__), Path("scripts/olmo32b_shared_sliding_bias.py"), report / "outcome.json",
               *(report / part for part in proof["pins"]))
    data = {**protocol, "device": str(device), "accelerator": torch.cuda.get_device_name(device),
            "arms": ARMS, "orders": ORDERS, "profile_forward_index": 7,
            "comparisons": PAIRINGS,
            "scope": "The same physical model and frozen inputs. Compare folded dense A/A, folded signed, "
                     "sharing one aligned additive bias across layers, and replaying both existing split "
                     "block graphs on masked calls. Match dense and signed caches in the extended graphs. "
                     "Benchmark real delivered output, full native logits, fallback, and signed K/V bits.",
            "source_sha256": {**protocol["source_sha256"], **{str(p): shared.sha256(p) for p in sources}}}
    if (out / "protocol.json").exists():
        raise ValueError("Choose a fresh comparison output path")
    shared.save(out / "protocol.json", data)
    return data


def trace(call, device):
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as captured:
        result = call()
        torch.cuda.synchronize(device)
    kernels = [event for event in captured.events() if event.device_type == DeviceType.CUDA]
    kernel_groups = defaultdict(lambda: {"calls": 0, "duration_us": 0.0})
    for event in kernels:
        if "fmha_cutlass" in event.name:
            family = "efficient_attention"
        elif "flash_fwd" in event.name:
            family = "flash_attention"
        elif "_append_and_restore" in event.name:
            family = "signed_append_and_restore"
        elif "CatArray" in event.name:
            family = "dense_cat"
        else:
            family = event.name[:160]
        kernel_groups[family]["calls"] += 1
        kernel_groups[family]["duration_us"] += event.device_time_total
    return result, {"cuda_kernels": len(kernels), "gpu_sum_us": sum(e.device_time_total for e in kernels),
                    "cuda_graph_replays": sum(e.name == "cudaGraphLaunch" for e in captured.events()),
                    "kernel_groups": dict(sorted(kernel_groups.items(), key=lambda pair: -pair[1]["duration_us"])),
                    "efficient_attention_symbols": dict(Counter(e.name for e in kernels if "fmha_cutlass" in e.name))}


def synthetic(device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for batch, length in ((1, 4096), (2, 4096), (1, 1303), (2, 1303)):
        def samples(shape):
            return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)

        q = samples((batch, 40, 1, 128))
        k = samples((batch, 8, length, 128))
        v = samples((batch, 8, length + 23, 128))[:, :, :length]
        for shape in ("visible", "patterned", "zero_row", "broadcast"):
            mask = torch.ones((1 if shape == "broadcast" else batch, 1, 1, length), device=device, dtype=torch.bool)
            if shape in ("patterned", "broadcast"):
                mask[0, :, :, ::7] = False
                if mask.shape[0] == 2:
                    mask[1, :, :, 1::5] = False
            elif shape == "zero_row":
                mask[0].fill_(False)
            bias = prepare_bias(mask, 8)
            scale = 128**-0.5
            def old():
                return folded_masked_sdpa(q, k, v, mask, scale=scale)

            def new():
                return efficient_masked_sdpa(q, k, v, bias, scale=scale)

            a, b = old(), new()
            if not signed.exact(a, b):
                raise ValueError("The direct ATen efficient attention changed a fixture")
            row = {"batch": batch, "length": length, "mask": shape, "exact_bf16_values": a.numel()}
            if (batch, length, shape) == (1, 4096, "patterned"):
                row["folded_dispatch"] = trace(old, device)[1]
                row["shared_bias_dispatch"] = trace(new, device)[1]
            rows.append(row)
    return rows


def summary(rows, plan):
    rng = np.random.default_rng(plan["seed"])
    output = {}
    for metric in native.MEASURES:
        values = [{a: row["arms"][a][metric] for a in ARMS} for row in rows]
        for row in values:
            row["folded_dense"] = (row["folded_dense_a"] + row["folded_dense_b"]) / 2
        comparisons = {
            left + "_vs_" + right: native.bootstrap_percent(
                [100 * (r[left] / r[right] - 1) for r in values], rng, plan["draws"],
            ) for left, right in PAIRINGS
        }
        output[metric] = {"median_ms": {a: median(r[a] for r in values) for a in (*ARMS, "folded_dense")},
                          "comparisons": comparisons, "aa_pass": all(abs(x) <= plan["aa_bound_pct"] for x in
                              comparisons["folded_dense_a_vs_folded_dense_b"]["ci95_pct"])}
    return output


@torch.inference_mode()
def run(out, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, device)
    shared.save(out / "synthetic.json", synthetic(device, plan["seed"]))
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("The physical model changed")
    print("Exact qualified weights loaded", flush=True)
    parity = {}
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        folded = FoldedSlidingAttention(model)
        prepared = SharedSlidingBias(model)
        layout = FusedSignedKeyCache(model)

        def request(prefix, arm, case, *, proof=False, reserve=plan["steps"] - 1, profile_decode=False):
            forward = model.forward
            batch = prefix.shape[0]
            compressed = arm.endswith("signed")
            masked_graphs = arm.startswith("graph_")
            direct = masked_graphs or arm == "bias_signed"
            path = prepared if direct else folded
            cache = layout.create(prefix.shape[1], reserve) if compressed else DynamicCache(config=model.config)
            start_counts = runtime.counts, path.calls, prepared.conversions, prepared.masked_graphs
            calls = 0
            profile_data = {}

            def wrapped(*args, **kwargs):
                nonlocal calls
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                calls += 1
                if profile_decode and calls == plan["profile_forward_index"]:
                    output, profile_data["decode_step"] = trace(lambda: forward(*args, **kwargs), device)
                    return output
                return forward(*args, **kwargs)

            split = runtime.blocks.split[batch]
            if masked_graphs:
                attention_context = prepared.active(split)
            elif direct:
                attention_context = prepared.active()
            else:
                attention_context = folded.active()
            with patch.object(model, "forward", wrapped), runtime.active(batch, readout=True), attention_context:
                result = native.stream(model, prefix, [device], audit=proof)
            row = result[0]
            row["graphs"] = [a - b for a, b in zip(runtime.counts, start_counts[0], strict=True)]
            row["folds"] = path.calls - start_counts[1]
            row["bias_conversions"] = prepared.conversions - start_counts[2]
            row["masked_graphs"] = prepared.masked_graphs - start_counts[3]
            row["signed_appends"] = sum(getattr(layer.update, "appends", 0) for layer in cache.layers)
            graph_calls = case["prior_graph_calls"][:]
            # Only the longest original shape has an explicit sliding mask.
            expected_steps = (reserve if compressed else plan["steps"] - 1) if case["timed"] else 0
            expected_folds = 48 * expected_steps
            expected_graphs = expected_folds if masked_graphs else 0
            # The split's captured projections replace the existing per-layer eager gather replay.
            graph_calls[batch] -= expected_graphs
            for index in (3 + 2 * (batch - 1), 4 + 2 * (batch - 1)):
                graph_calls[index] += expected_graphs
            expected = {"graphs": graph_calls, "folds": expected_folds,
                        "bias_conversions": expected_steps if direct else 0, "masked_graphs": expected_graphs,
                        "signed_appends": reserve * 64 if compressed else 0}
            if any(row[field] != required for field, required in expected.items()):
                shared.save(out / "dispatch_failure.json", {"arm": arm, "observed": row, "expected": expected})
                raise ValueError("The request left the preregistered exact dispatch paths")
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            if profile_decode:
                row["profile"] = profile_data
            return result

        for name in (PRIMARY, *(key for key in plan["cases"] if key != PRIMARY)):
            case = plan["cases"][name]
            prefix = torch.tensor(case["ids"], device=device)
            reference = request(prefix, "folded_dense_a", case, proof=True)
            expected_ids = reference[0]["delivered"]
            proof = {}
            for arm in ARMS[1:]:
                candidate = request(prefix, arm, case, proof=True)
                proof[arm] = (signed.compare(reference, candidate, layout) if arm.endswith("signed")
                              else native.check_exact(reference, candidate))
                proof[arm]["calls"] = {key: candidate[0][key] for key in
                                       ("graphs", "folds", "bias_conversions", "masked_graphs", "signed_appends")}
                del candidate
            if name == PRIMARY:
                # The graph route exits cleanly after reserve exhaustion. Its remaining masked steps
                # use native attention and are compared against the same model and exact KV layout.
                fallback = request(prefix, "graph_signed", case, proof=True, reserve=5)
                proof["after_capacity_fallback"] = signed.compare(reference, fallback, layout)
                proof["after_capacity_fallback"]["calls"] = {k: fallback[0][k] for k in
                                                             ("folds", "bias_conversions", "masked_graphs")}
                del fallback
            parity[name] = proof
            shared.save(out / "parity.json", parity)
            del reference
            print(name, "bitwise BF16 logits, K/V and deliveries", flush=True)
            if name != PRIMARY:
                continue
            profiles = {}
            for arm in ("folded_signed", "folded_dense_a", "bias_signed", "graph_signed", "graph_dense"):
                profiled = request(prefix, arm, case, profile_decode=True)[0]
                profiles[arm] = profiled["profile"]["decode_step"]
                if profiled["delivered"] != expected_ids:
                    raise ValueError("Profiler changed actual delivery")
                print("profile", arm, profiles[arm]["cuda_kernels"], round(profiles[arm]["gpu_sum_us"]), flush=True)
                shared.save(out / "profiles.json", profiles)
            rows = []
            for order in ORDERS:
                trial = {}
                for arm in order:
                    trial[arm] = request(prefix, arm, case)[0]
                    if trial[arm]["delivered"] != expected_ids:
                        raise ValueError("Timed request changed actual delivery")
                rows.append({"order": order, "arms": trial})
                shared.save(out / "rounds.json", rows)
                print("paired round", len(rows), {k: round(v["request_ms"], 2) for k, v in trial.items()}, flush=True)
            shared.save(out / "result.json", summary(rows, plan))
    shared.save(out / "outcome.json", {"all_shapes_exact": True, "physical_parameters": graph.release.TARGET,
                                       "pins": {name: shared.sha256(out / name) for name in
                                                ("protocol.json", "synthetic.json", "parity.json", "rounds.json",
                                                 "profiles.json", "result.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(exist_ok=True, parents=True)
    with (base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, torch.device(f"cuda:{args.gpu}"))
