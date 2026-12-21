"""Time bound signed appends against the same hook-preserving graph and native buffers."""

import argparse
import fcntl
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_hooked_sliding_split as parent
import numpy as np
import torch
from olmo32b_bound_signed_key_cache import BoundSignedKeyCache
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from olmo32b_hooked_sliding_split import HookedSlidingSplit
from transformers.cache_utils import DynamicCache

prior = parent.single
base, graph, shared, native = prior.base, prior.graph, prior.shared, prior.native
OUT = parent.OUT / "bound_launcher"
ARMS = ("existing_signed_a", "existing_signed_b", "bound_signed", "dense")
CYCLE = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*CYCLE, *(tuple(reversed(row)) for row in CYCLE))


def freeze(out, device):
    qualified = parent.OUT / "batch1"
    original = base.read(qualified / "protocol.json")
    evidence = base.read(qualified / "outcome.json")
    if (not evidence["all_shapes_exact"] or any(shared.sha256(qualified / f) != h
                                               for f, h in evidence["pins"].items())):
        raise ValueError("The exact repaired graph must be verified before timing launch binding")
    refs = (Path(__file__), Path("scripts/olmo32b_bound_signed_key_cache.py"), prior.OUT / "bound_launch_micro.json",
            qualified / "outcome.json", *(qualified / f for f in evidence["pins"]))
    study = {**original, "device": str(device), "arms": ARMS, "orders": ORDERS,
             "scope": "Identical hook-preserving masked graphs and native delivered greedy tokens. Compare "
                      "the fused signed launcher A/A, the same compiled signature with bound reuse, and dense.",
             "source_sha256": {**original["source_sha256"], **{str(p): shared.sha256(p) for p in refs}}}
    if (out / "protocol.json").exists():
        raise ValueError("New output required for launcher study")
    shared.save(out / "protocol.json", study)
    return study


def summary(rows, plan):
    rng = np.random.default_rng(plan["seed"])
    result = {}
    pairs = (("existing_signed_a", "existing_signed_b"), ("bound_signed", "existing_signed"),
             ("bound_signed", "dense"), ("existing_signed", "dense"))
    for measure in native.MEASURES:
        grid = [{arm: row[arm][measure] for arm in ARMS} for row in rows]
        for row in grid:
            row["existing_signed"] = (row["existing_signed_a"] + row["existing_signed_b"]) / 2
        comparisons = {left + "_vs_" + right: native.bootstrap_percent(
            [100 * (r[left] / r[right] - 1) for r in grid], rng, plan["draws"],
        ) for left, right in pairs}
        result[measure] = {"median_ms": {a: median(r[a] for r in grid) for a in (*ARMS, "existing_signed")},
                           "comparisons": comparisons,
                           "aa_pass": all(abs(x) <= plan["aa_bound_pct"] for x in
                               comparisons["existing_signed_a_vs_existing_signed_b"]["ci95_pct"])}
    return result


@torch.inference_mode()
def run(out, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, device)
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("The bound launcher requires the same qualified physical model")
    prior_routes = base.read(parent.OUT / "batch1/parity.json")
    parity = {}
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        prepared = HookedSlidingSplit(model)
        old = FusedSignedKeyCache(model)
        bound = BoundSignedKeyCache.from_signed(old)
        steps = plan["steps"] - 1

        def request(prefix, name, arm, *, proof=False, reserve=steps):
            layout = bound if arm == "bound_signed" else old
            cache = (DynamicCache(config=model.config) if arm == "dense"
                     else layout.create(prefix.shape[1], reserve))
            forward = model.forward
            initial = runtime.counts
            initial_masked = prepared.masked_graphs
            initial_bias = prepared.conversions

            def wrapped(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return forward(*args, **kwargs)

            split = runtime.blocks.split[prefix.shape[0]]
            with patch.object(model, "forward", wrapped), runtime.active(prefix.shape[0], readout=True), prepared.active(split):
                result = native.stream(model, prefix, [device], audit=proof)
            row = result[0]
            row["graphs"] = [f - i for i, f in zip(initial, runtime.counts, strict=True)]
            row["masked_graph_calls"] = prepared.masked_graphs - initial_masked
            row["prepared_masks"] = prepared.conversions - initial_bias
            row["bound_launches"] = sum(getattr(layer.update, "bound_launches", 0) for layer in cache.layers)
            if reserve == steps:
                route = prior_routes[name]["graph_dense" if arm == "dense" else "graph_signed"]["calls"]
                if (row["graphs"] != route["graphs"] or row["masked_graph_calls"] != route["masked_graphs"]
                        or row["prepared_masks"] != route["bias_conversions"]):
                    raise ValueError("Launcher change modified the exact graph coverage")
            if row["bound_launches"] != (64 * (reserve - 1) if arm == "bound_signed" else 0):
                shared.save(out / "dispatch_failure.json", {"arm": arm, "shape": name, "actual": row})
                raise ValueError("The complete request did not use the expected bound launch specialization")
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            return result

        for name, case in plan["cases"].items():
            prefix = torch.tensor(case["ids"], device=device)
            dense = request(prefix, name, "dense", proof=True)
            expected = dense[0]["delivered"]
            witnesses = {}
            for arm in ("existing_signed_a", "bound_signed", "after_capacity_fallback"):
                if arm == "after_capacity_fallback" and not case["timed"]:
                    continue
                fallback = arm == "after_capacity_fallback"
                alt = request(prefix, name, "bound_signed" if fallback else arm, proof=True, reserve=5 if fallback else steps)
                witnesses[arm] = prior.signed.compare(dense, alt, old)
                witnesses[arm]["launches"] = alt[0]["bound_launches"]
                print(name, "exact", arm, "bound launch count", alt[0]["bound_launches"], flush=True)
                del alt
            parity[name] = witnesses
            shared.save(out / "parity.json", parity)
            del dense
            if not case["timed"]:
                continue
            rows = []
            for order in ORDERS:
                trial = {arm: request(prefix, name, arm)[0] for arm in order}
                if any(row["delivered"] != expected for row in trial.values()):
                    raise ValueError("Bound launcher changed actual delivery")
                rows.append(trial)
                shared.save(out / "rounds.json", rows)
                print(name, "paired round", len(rows), {arm: round(r["request_ms"], 2) for arm, r in trial.items()},
                      flush=True)
            shared.save(out / "result.json", summary(rows, plan))
    shared.save(out / "outcome.json", {"all_shapes_exact": True, "physical_parameters": graph.release.TARGET,
                                       "pins": {name: shared.sha256(out / name) for name in
                                                ("protocol.json", "parity.json", "rounds.json", "result.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(exist_ok=True, parents=True)
    with (base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, torch.device(f"cuda:{args.gpu}"))
