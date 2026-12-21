"""Qualify one shared additive mask against folded attention without changing its graphs."""

import argparse
import fcntl
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_shared_sliding_bias as previous
import bench_olmo32b_shared_sliding_bias_b2 as long_batch
import numpy as np
import torch
from olmo32b_folded_masked_sdpa import FoldedSlidingAttention
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from olmo32b_shared_sliding_bias import SharedSlidingBias
from transformers.cache_utils import DynamicCache

base, graph, shared, native = previous.base, previous.graph, previous.shared, previous.native
OUT = previous.OUT / "prepared_bias_exact"
ARMS = ("folded_dense_a", "folded_dense_b", "folded_signed", "prepared_signed", "prepared_dense")
CYCLE = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*CYCLE, *(tuple(reversed(row)) for row in CYCLE))
PAIRINGS = (
    ("folded_dense_a", "folded_dense_b"), ("folded_signed", "folded_dense"), ("prepared_signed", "folded_signed"),
    ("prepared_signed", "folded_dense"), ("prepared_dense", "folded_dense"), ("prepared_signed", "prepared_dense"),
)


def freeze(out, batch, device):
    parent = previous.previous.OUT / "protocol.json"
    old = base.read(parent)
    if batch == 1:
        cases = old["cases"]
    else:
        parent = long_batch.OUT / "protocol.json"
        long = base.read(parent)
        alignments = [64, 0, 1104, 0, 0, 368, 368, 0, 24]
        cases = {"pg19_b2_4608": {"ids": long["ids"], "documents": long["documents"], "timed": True,
                                "prior_graph_calls": alignments}}
    params = {field: old[field] for field in ("draws", "seed", "steps", "physical_parameters", "aa_bound_pct")}
    paths = (Path(__file__), Path(previous.__file__), Path("scripts/olmo32b_shared_sliding_bias.py"), parent,
             graph.PACKAGE / graph.release.MANIFEST)
    study = {"device": str(device), "accelerator": torch.cuda.get_device_name(device), "cases": cases,
             "arms": ARMS, "orders": ORDERS, "comparisons": PAIRINGS, "profile_forward_index": 7, **params,
             "source_sha256": {str(p): shared.sha256(p) for p in paths},
             "scope": "Use identical split graph coverage and greedy sequence delivery for every arm. Share one "
                      "prepared mask only within each model forward. Compare it to folded boolean-mask SDPA, "
                      "retain dense A/A, and optimize dense and signed caches identically in the new arm."}
    if (out / "protocol.json").exists():
        raise ValueError("Choose an unused study path")
    shared.save(out / "protocol.json", study)
    return study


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
def run(out, batch, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, batch, device)
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("The qualified artifact changed")
    parity = {}
    steps = plan["steps"] - 1
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        folded = FoldedSlidingAttention(model)
        prepared = SharedSlidingBias(model)
        layout = FusedSignedKeyCache(model)

        def request(prefix, case, arm, *, proof=False, reserve=steps, trace=False):
            compressed = arm.endswith("signed")
            use_bias = arm.startswith("prepared_")
            attention = prepared if use_bias else folded
            cache = layout.create(prefix.shape[1], reserve) if compressed else DynamicCache(config=model.config)
            graph_calls, attention_calls, conversions = runtime.counts, attention.calls, prepared.conversions
            forward = model.forward
            calls = 0
            recorded = {}

            def wrapped(*args, **kwargs):
                nonlocal calls
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                calls += 1
                if trace and calls == plan["profile_forward_index"]:
                    output, recorded["decode"] = previous.trace(lambda: forward(*args, **kwargs), device)
                    return output
                return forward(*args, **kwargs)

            with patch.object(model, "forward", wrapped), runtime.active(prefix.shape[0], readout=True), attention.active():
                result = native.stream(model, prefix, [device], audit=proof)
            row = result[0]
            row["folded_calls"] = attention.calls - attention_calls
            row["bias_conversions"] = prepared.conversions - conversions
            row["graphs"] = [f - i for i, f in zip(graph_calls, runtime.counts, strict=True)]
            row["signed_appends"] = sum(getattr(layer.update, "appends", 0) for layer in cache.layers)
            expected_steps = (reserve if compressed else steps) if case["timed"] else 0
            expected = {"folded_calls": 48 * expected_steps, "bias_conversions": expected_steps if use_bias else 0,
                        "graphs": case["prior_graph_calls"], "signed_appends": 64 * reserve if compressed else 0}
            if any(row[k] != v for k, v in expected.items()):
                shared.save(out / "dispatch_failure.json", {"arm": arm, "observed": row, "expected": expected})
                raise ValueError(f"Unexpected prepared bias dispatch for {arm}")
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            if trace:
                row["profile"] = recorded["decode"]
            return result

        for name, case in plan["cases"].items():
            prefix = torch.tensor(case["ids"], device=device)
            fixed = request(prefix, case, "folded_dense_a", proof=True)
            ids = fixed[0]["delivered"]
            witnesses = {}
            for arm in (*ARMS[1:], "after_capacity_fallback"):
                if arm == "after_capacity_fallback" and not case["timed"]:
                    continue
                fallback = arm == "after_capacity_fallback"
                alt = request(prefix, case, "prepared_signed" if fallback else arm, proof=True,
                              reserve=5 if fallback else steps)
                witnesses[arm] = (previous.signed.compare(fixed, alt, layout) if arm.endswith("signed") or fallback
                                  else native.check_exact(fixed, alt))
                witnesses[arm]["calls"] = {k: alt[0][k] for k in ("folded_calls", "bias_conversions",
                                                                "graphs", "signed_appends")}
                del alt
                print(name, "exact", arm, flush=True)
            parity[name] = witnesses
            shared.save(out / "parity.json", parity)
            del fixed
            if not case["timed"]:
                continue
            profiles = {arm: request(prefix, case, arm, trace=True)[0]["profile"]
                        for arm in ("folded_dense_a", "folded_signed", "prepared_signed", "prepared_dense")}
            shared.save(out / "profiles.json", profiles)
            rows = []
            for order in ORDERS:
                trial = {}
                for arm in order:
                    trial[arm] = request(prefix, case, arm)[0]
                    if trial[arm]["delivered"] != ids:
                        raise ValueError(f"Timed {arm} changed the exact trajectory")
                rows.append({"order": order, "arms": trial})
                shared.save(out / "rounds.json", rows)
                print(name, "paired round", len(rows), {arm: round(r["request_ms"], 2) for arm, r in trial.items()},
                      flush=True)
            shared.save(out / "result.json", summary(rows, plan))
    shared.save(out / "outcome.json", {"all_shapes_exact": True, "physical_parameters": graph.release.TARGET,
                                       "pins": {name: shared.sha256(out / name) for name in
                                                ("protocol.json", "parity.json", "profiles.json", "rounds.json",
                                                 "result.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=(1, 2), type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    out = args.output or OUT / f"batch{args.batch}"
    out.mkdir(exist_ok=True, parents=True)
    with (base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, args.batch, torch.device(f"cuda:{args.gpu}"))
