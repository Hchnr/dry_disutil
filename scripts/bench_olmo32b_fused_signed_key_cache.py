"""Test a fused append against old signed and native KV under the same 32B graphs."""

import argparse
import fcntl
import os
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_exact_signed_key_cache as signed
import numpy as np
import torch
import torch.nn.functional as F
from olmo32b_exact_signed_key_cache import KeyLayout, SignedKeyCache, update
from olmo32b_fused_signed_key_cache import FusedLayer, FusedSignedKeyCache
from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer

graph, base, shared, native = signed.graph, signed.base, signed.shared, signed.native
OUT = signed.OUT / "fused_append"
ARMS = ("dense_a", "dense_b", "signed", "fused_signed")
CYCLE = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*CYCLE, *(tuple(reversed(r)) for r in CYCLE), *CYCLE)


def freeze(out, device):
    reference = signed.OUT / "outcome.json"
    initial = base.read(reference)
    if not initial["all_shapes_exact"] or initial["timed_shapes"] != 2 or any(
            shared.sha256(signed.OUT / name) != digest for name, digest in initial["pins"].items()):
        raise ValueError("The original signed-cache witnesses must all be intact")
    old = base.read(signed.OUT / "protocol.json")
    cases = {key: dict(v, timed=True) for key, v in old["cases"].items()}
    if (old["physical_parameters"] != graph.release.TARGET or old["steps"] != 24
            or [list(map(len, r["ids"])) for r in cases.values()] != [[3584], [1280, 1280], [4608]]):
        raise ValueError("Use the original fixed real prompts and physical model")
    files = (Path(__file__), Path("scripts/olmo32b_fused_signed_key_cache.py"), Path(signed.__file__), reference,
             *(signed.OUT / name for name in initial["pins"]))
    plan = {**old, "cases": cases, "device": str(device), "accelerator": torch.cuda.get_device_name(device),
            "orders": [list(row) for row in ORDERS], "arms": list(ARMS),
            "scope": "Hold the complete released checkpoint, native SDPA and split plus readout graphs fixed. "
                     "Use native A/A, previous grow-and-restore signed K, and bounded fused append. Arithmetically "
                     "unchanged native-V view, contiguous dense K at SDPA, and original signed key bits after eviction. "
                     "Require parity, 23 fused calls for all 64 layers, equal graph dispatch, and identical greedy IDs. "
                     "Predeclare complete request and intertoken comparisons in all three original real shapes.",
            "source_sha256": {**old["source_sha256"], **{str(p): shared.sha256(p) for p in files}}}
    lock = out / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan or (out / "outcome.json").exists():
            raise ValueError("Use an unused directory for a new condition or repeated experiment")
    else:
        shared.save(lock, plan)
    return plan


def synthetic(device, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    count = 0
    for pairs in (16, 39, 84, 175, 247):
        gain = torch.ones((8, 128), device=device, dtype=torch.bfloat16)
        index = torch.randperm(8 * 64, device=device, generator=gen)[:pairs]
        zero = index // 64 * 128 + index % 64
        gain.flatten()[zero] = gain.flatten()[zero + 64] = 0
        layout = KeyLayout(gain, 8, 128)
        dropped = layout.drop.long()

        def fresh(batch, length, dropped):
            value = torch.randn((batch, length, 8, 128), device=device, dtype=torch.bfloat16, generator=gen)
            signs = torch.randint(0, 2, (batch, length, dropped.numel()), device=device,
                                  dtype=torch.int16, generator=gen)
            key = value.clone()
            key.view(torch.int16).flatten(-2).index_copy_(-1, dropped, signs * -32768)
            return key.transpose(1, 2), value.transpose(1, 2)

        for batch, prefix, window in ((1, 1, 64), (2, 33, 64), (1, 103, 64), (2, 65, None),
                                      (1, 3584, 4096), (2, 1280, 4096)):
            build = DynamicLayer if window is None else partial(DynamicSlidingWindowLayer, window)
            old, new = build(), build()
            old.update = partial(update, old, old.update, layout)
            new.update = FusedLayer(new, layout, prefix, 6)
            for length in (prefix, 1, 1, 1, 1, 1, 1, 1, 2, 1):
                k, v = fresh(batch, length, dropped)
                a, b = old.update(k, v)
                c, d = new.update(k, v)
                if (not signed.exact(a, c) or not signed.exact(b, d) or not signed.exact(old.keys, new.keys)
                        or not signed.exact(old.values, new.values) or old.get_seq_length() != new.get_seq_length()
                        or old.get_mask_sizes(1) != new.get_mask_sizes(1)):
                    raise ValueError("An independent fixture disagrees during append, rollover, or fallback")
                if length == 1:
                    query = torch.randn((batch, 40, 1, 128), device=device, dtype=torch.bfloat16, generator=gen)
                    y = F.scaled_dot_product_attention(query, a, b, enable_gqa=True)
                    z = F.scaled_dot_product_attention(query, c, d, enable_gqa=True)
                    if not signed.exact(y, z):
                        raise ValueError("The reserved V stride changes native SDPA arithmetic")
                count += a.numel()
            if new.update.appends != 6 or new.update.enabled:
                raise ValueError("The independent fixture did not exercise the fallback beyond its reserve")
    return {"key_elements": count, "mask_window_and_overflow_exact": True, "sdpa_bf16_exact": True}


def summarize(rows, plan):
    rng = np.random.default_rng(plan["seed"])
    result = {}
    for metric in native.MEASURES:
        values = [[row["arms"][arm][metric] for arm in ARMS] for row in rows]
        contrasts = {
            "dense_aa": [100 * (a / b - 1) for a, b, c, d in values],
            "signed_vs_dense": [100 * (2 * c / (a + b) - 1) for a, b, c, d in values],
            "fused_vs_dense": [100 * (2 * d / (a + b) - 1) for a, b, c, d in values],
            "fused_vs_signed": [100 * (d / c - 1) for a, b, c, d in values],
        }
        comparisons = {k: native.bootstrap_percent(v, rng, plan["draws"]) for k, v in contrasts.items()}
        result[metric] = {"median_ms": dict(zip(ARMS, map(median, zip(*values, strict=True)), strict=True)),
                          "comparisons": comparisons, "aa_pass": all(
                              abs(v) <= plan["aa_bound_pct"] for v in comparisons["dense_aa"]["ci95_pct"])}
    return result


@torch.inference_mode()
def run(out, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, device)
    shared.save(out / "synthetic.json", synthetic(device, plan["seed"]))
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("The strict loaded model does not match the latest fully verified physical shape")
    print("Exact qualified weights loaded", flush=True)
    parity, timings, results = {}, {}, {}
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        previous = SignedKeyCache(model)
        fused = FusedSignedKeyCache.from_signed(previous)
        expected_calls = (plan["steps"] - 1) * sum(bool(k.words) for k in previous.layouts)

        def request(prefix, arm, proof=False):
            forward = model.forward
            if arm == "fused_signed":
                cache = fused.create(prefix.shape[1], plan["steps"] - 1)
            elif arm == "signed":
                cache = previous.create()
            else:
                cache = DynamicCache(config=model.config)

            def wrapped(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return forward(*args, **kwargs)

            before = runtime.counts
            with patch.object(model, "forward", wrapped), runtime.active(prefix.shape[0], readout=True):
                result = native.stream(model, prefix, [device], audit=proof)
            result[0]["graph_calls"] = tuple(a - b for a, b in zip(runtime.counts, before, strict=True))
            calls = sum(getattr(layer.update, "appends", 0) for layer in cache.layers)
            if calls != (expected_calls if arm == "fused_signed" else 0):
                raise ValueError("The physical fused append did not cover every selected decode layer")
            result[0]["fused_appends"] = calls
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            return result

        for key, case in plan["cases"].items():
            prefix = torch.tensor(case["ids"], device=device)
            a, b, c, d = (request(prefix, arm, proof=True) for arm in ARMS)
            proof = {"dense_aa": native.check_exact(a, b), "signed": signed.compare(a, c, previous),
                     "fused_signed": signed.compare(a, d, fused), "old_graph_calls": c[0]["graph_calls"],
                     "new_graph_calls": d[0]["graph_calls"], "fused_appends": d[0]["fused_appends"]}
            expected = a[0]["delivered"]
            dispatch = a[0]["graph_calls"]
            if any(t[0]["graph_calls"] != dispatch for t in (b, c, d)):
                raise ValueError("Cache variants did not use the same graph execution")
            del a, b, c, d
            parity[key] = proof
            shared.save(out / "parity.json", parity)
            print(key, "all logits, effective K/V and delivered IDs exact", flush=True)
            rows = []
            for order in ORDERS:
                trial = {}
                for arm in order:
                    row, _ = request(prefix, arm)
                    if row["delivered"] != expected or row["graph_calls"] != dispatch:
                        raise ValueError("The timed comparison changed actual delivery or split-graph coverage")
                    trial[arm] = row
                rows.append({"order": order, "arms": trial})
                print(key, len(rows), {arm: round(row["request_ms"], 2) for arm, row in trial.items()}, flush=True)
            timings[key] = rows
            results[key] = summarize(rows, plan)
            shared.save(out / "rounds.json", timings)
            shared.save(out / "result.json", results)
    shared.save(out / "outcome.json", {"all_shapes_exact": True, "physical_parameters": graph.release.TARGET,
                                       "pins": {k: shared.sha256(out / k) for k in
                                                ("protocol.json", "synthetic.json", "parity.json", "rounds.json", "result.json")}})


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
