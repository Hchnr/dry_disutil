"""Validate zero-stride masked GQA with the same qualified 32B inference graph."""

import argparse
import fcntl
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_fused_signed_key_cache as previous
import numpy as np
import torch
from olmo32b_folded_masked_sdpa import FoldedSlidingAttention, folded_masked_sdpa
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import repeat_kv

graph, base, shared, native = previous.graph, previous.base, previous.shared, previous.native
OUT = previous.OUT / "folded_masked_sdpa"
ARMS = ("dense_a", "dense_b", "fused", "folded_fused", "folded_dense")
CYCLE = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*CYCLE, *(tuple(reversed(row)) for row in CYCLE))
PRIMARY = "pg19_b1_4608"


def freeze(out, device):
    prior = base.read(previous.OUT / "outcome.json")
    if (not prior["all_shapes_exact"] or prior["physical_parameters"] != graph.release.TARGET
            or any(shared.sha256(previous.OUT / p) != digest for p, digest in prior["pins"].items())):
        raise ValueError("The frozen fused-cache receipts must be unchanged")
    plan = base.read(previous.OUT / "protocol.json")
    old_proof = base.read(previous.OUT / "parity.json")
    cases = {name: {**row, "timed": name == PRIMARY, "prior_graph_calls": old_proof[name]["new_graph_calls"]}
             for name, row in plan["cases"].items()}
    if old_proof[PRIMARY]["new_graph_calls"] != [64, 1104, 0, 368, 368, 0, 0, 24, 0]:
        raise ValueError("The expected original 48 masked and 16 unmasked layers must be frozen")
    pins = (Path(__file__), Path("scripts/olmo32b_folded_masked_sdpa.py"), Path(previous.__file__),
            previous.OUT / "outcome.json", *(previous.OUT / p for p in prior["pins"]))
    plan = {**plan, "device": str(device), "accelerator": torch.cuda.get_device_name(device), "cases": cases,
            "arms": list(ARMS), "orders": [list(row) for row in ORDERS], "masked_appends": 48 * 23,
            "source_sha256": {**plan["source_sha256"], **{str(p): shared.sha256(p) for p in pins}},
            "scope": "Freeze the existing compact projections, weight residency, BF16 decoder graphs and causal "
                     "sliding mask. For eligible masked SDPA groups replace explicit repeated K/V by zero-stride "
                     "views with the KV head axis folded into batch. Match dense A/A, previous fused signed, and "
                     "dense and fused signed under the same new folded attention. Time only the existing 4,608 "
                     "prefix. Require the two unmasked shapes to preserve the preceding exact paths and a separate "
                     "five-step reserve exhaustion to preserve output on native masked fallback."}
    target = out / "protocol.json"
    if target.exists():
        if base.read(target) != plan or (out / "outcome.json").exists():
            raise ValueError("Preserve prior records and choose a fresh path for a changed or completed run")
    else:
        shared.save(target, plan)
    return plan


def micro(device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = []

    def gpu_us(call):
        for _ in range(6):
            call()
        samples = []
        for _ in range(8):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(16):
                call()
            end.record()
            end.synchronize()
            samples.append(1000 * begin.elapsed_time(end) / 16)
        return median(samples)

    for batch, length in ((1, 4096), (2, 4096), (1, 1303), (2, 1303)):
        def rand(shape):
            return torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16)

        query = rand((batch, 40, 1, 128))
        key = rand((batch, 8, length, 128))
        value = rand((batch, 8, length + 22, 128))[:, :, :length]
        for patterned in (False, True):
            mask = torch.ones((batch, 1, 1, length), device=device, dtype=torch.bool)
            if patterned:
                mask[0, :, :, ::7] = False
                if batch == 2:
                    mask[1, :, :, 1::5] = False

            def stock(q, k, v, m):
                return F.scaled_dot_product_attention(q, repeat_kv(k, 5), repeat_kv(v, 5),
                                                      attn_mask=m, is_causal=False).transpose(1, 2).contiguous()

            def direct(q, k, v, m):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=m, is_causal=False,
                                                      enable_gqa=True).transpose(1, 2).contiguous()

            args = query, key, value, mask
            folded = partial(folded_masked_sdpa, *args, scale=None)
            raw, alt = stock(*args), folded()
            if not previous.signed.exact(raw, alt):
                raise ValueError("Native masked SDPA bit equality failed the independent layout fixture")
            alternate = direct(*args)
            errors = int((alternate.view(torch.int16) != raw.view(torch.int16)).sum())
            a = gpu_us(partial(stock, *args))
            b = gpu_us(folded)
            rows.append({"batch": batch, "length": length, "patterned": patterned, "logits_exact": raw.numel(),
                         "direct_gqa_different_bf16": errors, "stock_us": a, "folded_us": b})
    return {"all_exact": True, "cases": rows}


def summary(rows, plan):
    rng = np.random.default_rng(plan["seed"])
    output = {}
    for metric in native.MEASURES:
        values = [{a: row["arms"][a][metric] for a in ARMS} for row in rows]
        for row in values:
            row["dense"] = (row["dense_a"] + row["dense_b"]) / 2
        comparisons = {}
        for left, right in (("dense_a", "dense_b"), ("fused", "dense"), ("folded_fused", "dense"),
                            ("folded_fused", "fused"), ("folded_dense", "dense"), ("folded_fused", "folded_dense")):
            comparisons[left + "_vs_" + right] = native.bootstrap_percent(
                [100 * (v[left] / v[right] - 1) for v in values], rng, plan["draws"])
        output[metric] = {"median_ms": {a: median(r[a] for r in values) for a in (*ARMS, "dense")},
                          "comparisons": comparisons, "aa_pass": all(abs(x) <= plan["aa_bound_pct"] for x in
                                                                    comparisons["dense_a_vs_dense_b"]["ci95_pct"])}
    return output


@torch.inference_mode()
def run(out, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, device)
    shared.save(out / "micro.json", micro(device, plan["seed"]))
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("Physical parameter budget changed")
    print("Exact qualified weights loaded", flush=True)
    parity = {}
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        folded = FoldedSlidingAttention(model)
        layout = FusedSignedKeyCache(model)

        def request(prefix, arm, graph_calls, expected_folds, proof=False, reserve=plan["steps"] - 1):
            forward = model.forward
            compressed = arm in ("fused", "folded_fused")
            cache = layout.create(prefix.shape[1], reserve) if compressed else DynamicCache(config=model.config)

            def wrapped(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return forward(*args, **kwargs)

            gpu_graphs, folds = runtime.counts, folded.calls
            attention_context = folded.active() if arm.startswith("folded_") else nullcontext()
            with patch.object(model, "forward", wrapped), runtime.active(prefix.shape[0], readout=True), attention_context:
                result = native.stream(model, prefix, [device], audit=proof)
            result[0]["folds"] = folded.calls - folds
            result[0]["graphs"] = [a - b for a, b in zip(runtime.counts, gpu_graphs, strict=True)]
            result[0]["fused_appends"] = sum(getattr(layer.update, "appends", 0) for layer in cache.layers)
            required = reserve * 64 if compressed else 0
            if (result[0]["graphs"] != graph_calls or result[0]["folds"] != expected_folds
                    or result[0]["fused_appends"] != required):
                shared.save(out / "coverage_failure.json", {"arm": arm, "actual": result[0],
                            "required": {"graphs": graph_calls, "folds": expected_folds, "fused_appends": required}})
                raise ValueError("The comparison left the frozen graph or cache route")
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            return result

        for name in (PRIMARY, *(key for key in plan["cases"] if key != PRIMARY)):
            row = plan["cases"][name]
            prefix = torch.tensor(row["ids"], device=device)
            graphed = row["prior_graph_calls"]
            expected = plan["masked_appends"] if name == PRIMARY else 0
            reference = request(prefix, "dense_a", graphed, 0, proof=True)
            expected_ids = reference[0]["delivered"]
            proof = {}
            for arm in ARMS[1:]:
                timed = request(prefix, arm, graphed, expected if arm.startswith("folded_") else 0, proof=True)
                proof[arm] = (previous.signed.compare(reference, timed, layout) if arm in ("fused", "folded_fused")
                              else native.check_exact(reference, timed))
                proof[arm]["calls"] = {k: timed[0][k] for k in ("graphs", "folds", "fused_appends")}
                del timed
            if name == PRIMARY:
                fallback = request(prefix, "folded_fused", graphed, 48 * 5, proof=True, reserve=5)
                proof["after_capacity_fallback"] = previous.signed.compare(reference, fallback, layout)
                proof["after_capacity_fallback"]["calls"] = {k: fallback[0][k] for k in ("folds", "fused_appends", "graphs")}
                del fallback
            del reference
            parity[name] = proof
            shared.save(out / "parity.json", parity)
            print(name, "bitwise native logits, K/V and deliveries", flush=True)
            if not row["timed"]:
                continue
            rows = []
            for order in ORDERS:
                trial = {}
                for arm in order:
                    item, _ = request(prefix, arm, graphed, expected if arm.startswith("folded_") else 0)
                    if item["delivered"] != expected_ids:
                        raise ValueError("A timed route changed actual greedy generation")
                    trial[arm] = item
                rows.append({"order": order, "arms": trial})
                print(name, len(rows), {k: round(v["request_ms"], 2) for k, v in trial.items()}, flush=True)
            shared.save(out / "rounds.json", rows)
            shared.save(out / "result.json", summary(rows, plan))
    shared.save(out / "outcome.json", {"all_shapes_exact": True, "physical_parameters": graph.release.TARGET,
                                       "pins": {k: shared.sha256(out / k) for k in
                                                ("protocol.json", "micro.json", "parity.json", "rounds.json", "result.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(exist_ok=True, parents=True)
    with (base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, torch.device(f"cuda:{args.gpu}"))
