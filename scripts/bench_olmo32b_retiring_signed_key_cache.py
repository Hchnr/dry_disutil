"""Audit physical retirement of compact KV rows on mixed-length OLMo 32B serving."""

import argparse
import fcntl
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_olmo32b_bounded_sliding_reserve as prior
import numpy as np
import torch
from olmo32b_bounded_sliding_reserve import RebasedSlidingLayer
from olmo32b_exact_signed_key_cache import KeyLayout
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from olmo32b_geometric_full_reserve import GeometricallyBoundedSignedKeyCache, GeometricFullLayer
from olmo32b_hooked_sliding_split import HookedSlidingSplit
from olmo32b_retiring_signed_key_cache import RetiringSignedKeyCache, select_rows
from tokenizers import Tokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer

from drydistill.compact_cache import kv_bytes

base, graph, native, shared, signed = prior.base, prior.graph, prior.native, prior.shared, prior.signed
OUT = prior.OUT / "retiring_signed_rows"
ARMS = ("dense_a", "dense_b", "geometric_native", "geometric_retire", "geometric_hold")
ORDERS = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
PAIRS = (
    ("dense_a", "dense_b"),
    ("geometric_retire", "dense"),
    ("geometric_retire", "geometric_native"),
    ("geometric_retire", "geometric_hold"),
)
METRICS = (
    "request_ms", "retire_ms", "decode_after_retirement_ms", "delivered_tokens_per_s",
    "allocator_request_peak_bytes", "allocator_decode_peak_bytes",
    "allocator_post_retire_bytes", "retained_kv_bytes", "packed_appends", "sliding_graphs",
)
SEED = 20261220
LIMITS = (24, 7)
RESERVE, SPAN, FULL_SPAN = 4096, 8, 64


def freeze(out, lengths, device):
    tokenizer_path = graph.PACKAGE / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    pad_id = tokenizer.token_to_id("<|endoftext|>")
    if pad_id is None:
        pad_id = base.read(graph.PACKAGE / "config.json")["pad_token_id"]
    exclude = {f"pg19-test-{i}" for i in (40700, 10356, 10762, 15562, 10146, 10321)}
    books, ids = [], []
    for length in lengths:
        for row in native.read_jsonl(prior.DATA):
            if str(row["id"]) in exclude:
                continue
            tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
            if len(tokens) >= length:
                ids.append(tokens[:length])
                books.append(row["id"])
                exclude.add(str(row["id"]))
                break
        else:
            raise ValueError(f"No independent PG-19 book with {length} tokens")
    files = (prior.DATA, tokenizer_path, Path(__file__), graph.PACKAGE / graph.release.MANIFEST,
             Path("scripts/olmo32b_retiring_signed_key_cache.py"),
             Path("scripts/olmo32b_geometric_full_reserve.py"), Path("scripts/olmo32b_hooked_sliding_split.py"))
    plan = {"documents": books, "lengths": lengths, "ids": ids, "pad_id": pad_id,
            "delivery_limits": LIMITS, "continuation_quota": RESERVE, "sliding_span": SPAN,
            "initial_full_span": FULL_SPAN, "forced_fallback_quota": 10,
            "device": str(device), "accelerator": torch.cuda.get_device_name(device),
            "physical_parameters": graph.release.TARGET, "round_orders": ORDERS,
            "pins": {str(path): shared.sha256(path) for path in files},
            "scope": "Native left-padding mask and padded absolute position IDs, same real B2→B1 schedule in "
                     "the two dense and two retirement arms. The completion trigger is distinct per-row delivery "
                     "limits. An additional signed B2 arm keeps the finished row resident."}
    if (out / "protocol.json").exists():
        raise ValueError("Use a fresh receipt directory")
    shared.save(out / "protocol.json", plan)
    return plan


def boundaries(device):
    gen = torch.Generator(device=device).manual_seed(SEED)
    gain = torch.ones((8, 128), device=device, dtype=torch.bfloat16)
    gain[:4, :29] = gain[:4, 64:93] = 0
    layout = KeyLayout(gain, 8, 128)

    def sample(batch, count):
        key = torch.randn((batch, count, 8, 128), device=device, dtype=torch.bfloat16, generator=gen)
        value = torch.randn(key.shape, device=device, dtype=key.dtype, generator=gen)
        signs = torch.randint(0, 2, (batch, count, layout.drop.numel()), device=device,
                              dtype=torch.int16, generator=gen)
        key.view(torch.int16).flatten(-2).index_copy_(-1, layout.drop.long(), signs * -32768)
        return key.transpose(1, 2), value.transpose(1, 2)

    results = []
    for layer_factory, updater_type in ((DynamicLayer, GeometricFullLayer),
                                        (lambda: DynamicSlidingWindowLayer(64), RebasedSlidingLayer)):
        for drop_at, survivor in ((3, -1), (6, 0), (14, 0)):
            ref, candidate = layer_factory(), layer_factory()
            candidate.update = updater_type(candidate, layout, 129, 12, 4)
            retained = 0
            for step, length in enumerate((129, *((1,) * 22), 3)):
                batch = 2 if step <= drop_at else 1
                key, value = sample(batch, length)
                expected = ref.update(key, value)
                actual = candidate.update(key, value)
                if not all(signed.exact(a, b) for a, b in zip(expected, actual, strict=True)):
                    raise ValueError("Attention operands changed after row retirement")
                if step == drop_at:
                    indices = torch.tensor([survivor], device=device)
                    spare = candidate.update.capacity - candidate.update.slot
                    rebases = candidate.update.rebases
                    ref.batch_select_indices(indices)
                    select_rows((candidate,), indices)
                    if candidate.update.enabled and (candidate.update.packed.shape[0] != 1
                            or candidate.update.capacity - candidate.update.slot != spare
                            or candidate.update.rebases != rebases):
                        raise ValueError("Physical retirement changed reserve or rebase accounting")
                if (not signed.exact(ref.keys, layout.unpack(candidate.keys))
                        or not signed.exact(ref.values, candidate.values)
                        or ref.get_seq_length() != candidate.get_seq_length()
                        or ref.get_mask_sizes(1) != candidate.get_mask_sizes(1)):
                    raise ValueError("Batch select changed stored bits or native coordinates")
                retained += ref.keys.numel() + ref.values.numel()
            if hasattr(candidate.update, "packed") or candidate.update.appends != 12:
                raise ValueError("Expected the unchanged reserve to expire")
            results.append({"sliding": ref.is_sliding, "retired_at_append": drop_at, "survivor": survivor,
                            "bitwise_retained_elements": retained, "quota_expired": True})
    return results


def snapshot(cache, layouts=None):
    layers = []
    for i, layer in enumerate(cache.layers):
        key = layer.keys
        if layouts is not None and layouts[i].words:
            key = layouts[i].unpack(key)
        layers.append((key.cpu(), layer.values.cpu(), layer.get_seq_length(), layer.get_mask_sizes(1)))
    return layers


def compare(reference, candidate):
    count = 0
    for left, right in zip(reference, candidate, strict=True):
        for expected, actual in zip(left, right, strict=True):
            if torch.is_tensor(expected):
                if not signed.exact(expected, actual):
                    differing = int((expected.view(torch.int16) != actual.view(torch.int16)).sum())
                    raise ValueError(f"Bitwise parity failed for {differing} of {expected.numel()} BF16 values")
                count += expected.numel()
            elif expected != actual:
                raise ValueError(f"Native cache coordinates changed from {expected} to {actual}")
    return count


def summarize(rounds):
    rng = np.random.default_rng(SEED)
    out = {}
    for metric in METRICS:
        rows = [{arm: trial[arm][metric] for arm in ARMS} for trial in rounds]
        for row in rows:
            row["dense"] = (row["dense_a"] + row["dense_b"]) / 2
        intervals = {}
        for current, control in PAIRS:
            if all(row[control] > 0 for row in rows):
                intervals[f"{current}_vs_{control}"] = native.bootstrap_percent(
                    [100 * (row[current] / row[control] - 1) for row in rows], rng, 10_000)
        out[metric] = {"median": {arm: median(row[arm] for row in rows) for arm in rows[0]},
                       "paired": intervals}
    return out


@torch.inference_mode()
def run(out, lengths, device, fixtures_only):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    shared.save(out / "boundary_checks.json", boundaries(device))
    print("Exact CUDA fixture covers packed ±0, either survivor, growth, window rollover and quota exhaustion", flush=True)
    if fixtures_only:
        return
    plan = freeze(out, lengths, device)
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != graph.release.TARGET:
        raise ValueError("The physical checkpoint changed")
    print(f"Resident 32B, PG-19 books {plan['documents']}, lengths {lengths}", flush=True)
    width = max(lengths)
    prefix = torch.tensor([[plan["pad_id"]] * (width - n) + ids
                           for n, ids in zip(lengths, plan["ids"], strict=True)], device=device)
    mask = torch.ones((2, width + LIMITS[0] - 1), dtype=torch.long, device=device)
    for row, length in enumerate(lengths):
        mask[row, :width - length] = 0
    mask[1, width + LIMITS[1] - 1:] = 0
    survivor = torch.tensor([0], dtype=torch.long)
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        hooked = HookedSlidingSplit(model)
        baseline = FusedSignedKeyCache(model)
        normal = GeometricallyBoundedSignedKeyCache.from_signed(baseline)
        packed = RetiringSignedKeyCache.from_signed(baseline)

        def request(arm, *, audit=False, quota=RESERVE):
            signed_arm = arm.startswith("geometric")
            hold = arm == "geometric_hold"
            retire = arm == "geometric_retire"
            factory = packed if retire else normal
            cache = (factory.create(width, quota, span=SPAN, full_span=FULL_SPAN)
                     if signed_arm else DynamicCache(config=model.config))
            tokens = prefix
            deliveries, saved = [], []
            cache_before = cache_after = None
            torch.cuda.synchronize(device)
            memory_base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            counts_before = runtime.counts
            masked_before = hooked.masked_graphs

            def generate(batch, start, end):
                nonlocal tokens
                with runtime.active(batch, readout=True), hooked.active(runtime.blocks.split[batch]):
                    for step in range(start, end):
                        attention = mask[:batch, :width + step]
                        output = model(input_ids=tokens, attention_mask=attention, past_key_values=cache,
                                       use_cache=True, logits_to_keep=1)
                        tokens = output.logits[:, -1].argmax(-1, keepdim=True)
                        active = batch if step < LIMITS[1] else 1
                        deliveries.append(tokens[:active, 0].tolist())
                        if audit:
                            saved.append(output.logits[:active, -1].cpu())

            generate(2, 0, LIMITS[1])
            if audit and not hold:
                cache_before = snapshot(cache, baseline.layouts if signed_arm else None)
            early_peak = torch.cuda.max_memory_allocated(device) - memory_base
            pre_retire_storage = kv_bytes(cache)["storage"]
            torch.cuda.reset_peak_memory_stats(device)
            retire_start = perf_counter()
            if not hold:
                cache.batch_select_indices(survivor)
                tokens = tokens[:1]
            torch.cuda.synchronize(device)
            retirement_s = perf_counter() - retire_start
            post_retire_storage = kv_bytes(cache)["storage"]
            post_retire_allocated = torch.cuda.memory_allocated(device) - memory_base
            if audit and not hold:
                cache_after = snapshot(cache, baseline.layouts if signed_arm else None)
            decode_start = perf_counter()
            generate(2 if hold else 1, LIMITS[1], LIMITS[0])
            finish = perf_counter()
            decode_peak = torch.cuda.max_memory_allocated(device) - memory_base
            if cache.get_seq_length() != width + LIMITS[0] - 1:
                raise ValueError("The native cache failed to keep the original shared clock")
            if any(len(row) != (2 if step < LIMITS[1] else 1) for step, row in enumerate(deliveries)):
                raise ValueError("Incorrect active row count at delivery")
            appends = sum(getattr(layer.update, "appends", 0) for layer in cache.layers)
            masked = hooked.masked_graphs - masked_before
            expected = (min(LIMITS[0] - 1, quota) if retire or hold else min(LIMITS[1] - 1, quota)
                        if signed_arm else 0)
            if appends != expected * 64 or masked != (expected if signed_arm else LIMITS[0] - 1) * 48:
                raise ValueError(f"{arm} unexpected dispatch appends={appends}, masked={masked}, expected={expected}")
            metrics = {"request_ms": (finish - started) * 1000, "retire_ms": retirement_s * 1000,
                       "decode_after_retirement_ms": (finish - decode_start) * 1000,
                       "delivered_tokens_per_s": sum(LIMITS) / (finish - started),
                       "allocator_request_peak_bytes": max(early_peak, decode_peak),
                       "allocator_decode_peak_bytes": decode_peak, "allocator_post_retire_bytes": post_retire_allocated,
                       "pre_retire_kv_bytes": pre_retire_storage, "post_retire_kv_bytes": post_retire_storage,
                       "retained_kv_bytes": kv_bytes(cache)["storage"], "packed_appends": appends,
                       "sliding_graphs": masked, "split_counts": [b - a for a, b in
                           zip(counts_before, runtime.counts, strict=True)], "delivered": deliveries}
            cache_final = snapshot(cache, baseline.layouts if signed_arm else None) if audit and not hold else None
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            return metrics, (saved, cache_before, cache_after, cache_final)

        reference, proof = request("dense_a", audit=True)
        parity = {}
        for arm in (*ARMS[1:], "geometric_retire_fallback"):
            if arm.endswith("_fallback"):
                metrics, evidence = request("geometric_retire", audit=True, quota=plan["forced_fallback_quota"])
            else:
                metrics, evidence = request(arm, audit=True)
            if arm == "geometric_hold":
                difference = [i for i, (a, b) in enumerate(zip(proof[0], evidence[0], strict=True))
                              if not signed.exact(a, b)]
                ids = [i for i, (a, b) in enumerate(zip(reference["delivered"], metrics["delivered"], strict=True))
                       if a != b]
                parity[arm] = {"different_logit_steps_zero_based": difference, "different_id_steps_zero_based": ids,
                               "metrics": metrics}
            else:
                if reference["delivered"] != metrics["delivered"]:
                    raise ValueError(f"Delivered token IDs changed in {arm}")
                values = compare([tuple(proof[0])], [tuple(evidence[0])])
                cache_values = [compare(a, b) for a, b in zip(proof[1:], evidence[1:], strict=True)]
                parity[arm] = {"bitwise_logits": values, "bitwise_cache_values": cache_values, "metrics": metrics}
            del evidence
            print("Parity", arm, {k: v for k, v in parity[arm].items() if k != "metrics"}, flush=True)
            shared.save(out / "parity.json", parity)
        del proof
        rounds = []
        for order in ORDERS:
            rows = {}
            for arm in order:
                rows[arm], _ = request(arm)
                expected = parity[arm]["metrics"]["delivered"] if arm == "geometric_hold" else reference["delivered"]
                if rows[arm]["delivered"] != expected:
                    raise ValueError(f"Measured {arm} changed request generation")
            rounds.append(rows)
            shared.save(out / "rounds.json", rounds)
            print("Timings", len(rounds), {k: round(v["request_ms"], 1) for k, v in rows.items()}, flush=True)
        shared.save(out / "result.json", summarize(rounds))
    shared.save(out / "outcome.json", {"exact_same_schedule": True, "physical_parameters": graph.release.TARGET,
                                      "pins": {name: shared.sha256(out / name) for name in
                                          ("protocol.json", "boundary_checks.json", "parity.json",
                                           "rounds.json", "result.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--lengths", type=int, nargs=2, default=(8192, 3072))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--fixtures-only", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with (base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, args.lengths, torch.device(f"cuda:{args.gpu}"), args.fixtures_only)
