"""Audit and time bit-exact signed-key cache storage in released 32B requests."""

import argparse
import fcntl
import os
from functools import partial
from itertools import permutations
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_exact_shared_runtime as graph
import numpy as np
import torch
from olmo32b_exact_signed_key_cache import KeyLayout, SignedKeyCache, update
from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer

from drydistill.compact_cache import kv_bytes

base, shared, native = graph.base, graph.shared, graph.native
OUT = graph.release.REPORT / "signed_key_cache_runtime"
ARMS = ("dense_a", "dense_b", "exact_signed_key")
ORDERS = tuple(permutations(ARMS)) * 2


def exact(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.contiguous().view(torch.uint8).equal(
        b.contiguous().view(torch.uint8))


def freeze(out, device):
    original = native.REPORT / "protocol.json"
    long, = [r for r in base.read(original)["requests"] if r["name"] == "pg19_b1_4608"]
    pg, = base.read(graph.PG19)["requests"]
    c4 = base.read(graph.C4)["case"]
    requests = {"pg19_b1_3584": {"ids": [pg["ids"]], "documents": [pg["document"]], "timed": True},
                "c4_b2_1280": {"ids": c4["ids"], "documents": c4["documents"], "timed": True},
                "pg19_b1_4608": {"ids": long["ids"], "documents": long["documents"], "timed": False}}
    if [list(map(len, v["ids"])) for v in requests.values()] != [[3584], [1280, 1280], [4608]]:
        raise ValueError("Reproduce the three frozen real request shapes")
    release = graph.release
    qualified = release.REPORT / "outcome.json"
    manifest = graph.PACKAGE / release.MANIFEST
    if (base.read(qualified) != {"selected": release.ROLE, "independent_pass": True,
                                 "original_utility": "pass", "finished": True}
            or base.read(manifest)["physical_parameters"] != release.TARGET):
        raise ValueError("Expected the fully admitted 32B checkpoint")
    pins = (Path(__file__), Path(release.__file__), Path(graph.__file__), original, graph.PG19, graph.C4, qualified,
            Path("scripts/olmo32b_exact_signed_key_cache.py"), Path("scripts/olmo32b_exact_shared_runtime.py"),
            Path("scripts/olmo32b_single_split_decoder.py"), Path("scripts/olmo32b_split_decoder_graph.py"),
            Path("src/drydistill/compact_gqa_prefill_epilogue.py"), manifest,
            Path(__import__("transformers.cache_utils", fromlist=["DynamicCache"]).__file__))
    plan = {"physical_parameters": release.TARGET, "device": str(device), "accelerator": torch.cuda.get_device_name(device),
            "steps": native.STEPS, "cases": requests, "orders": [list(v) for v in ORDERS], "draws": 20000,
            "seed": 20261220, "aa_bound_pct": 5,
            "scope": "On the exact shared-output checkpoint and identical split block/readout graphs, compare "
                     "stock DynamicCache to physical BF16 kept-key words plus 16 packed zero signs per word. "
                     "Restore stock SDPA key shape and all bits. Preserve the native rolling window, lengths, "
                     "value storage, masks and complete logical logits. Measure storage and actual wall time separately.",
            "source_sha256": {str(p): shared.sha256(p) for p in pins}}
    lock = out / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan or (out / "outcome.json").exists():
            raise ValueError("A different or completed protocol requires a fresh directory")
    else:
        shared.save(lock, plan)
    return plan


def synthetic(device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    gain = torch.ones((8, 128), device=device, dtype=torch.bfloat16)
    gain[:4, :31] = 0
    gain[:4, 64:95] = 0
    gain[4, 10] = gain[4, 74] = 0
    layout = KeyLayout(gain, 8, 128)

    def data(batch, length):
        key = torch.randn((batch, length, 8, 128), device=device, dtype=torch.bfloat16, generator=generator)
        signs = torch.randint(0, 2, (batch, length, layout.drop.numel()), device=device,
                              dtype=torch.int16, generator=generator)
        key.view(torch.int16).flatten(-2).index_copy_(-1, layout.drop.long(), signs * -32768)
        return key.transpose(1, 2)

    tested = 0
    for batch in (1, 2):
        for length in (1, 3, 70, 513):
            key = data(batch, length)
            if not exact(layout.unpack(layout.pack(key)), key):
                raise ValueError("Signed BF16 key encoding failed an independent tensor check")
            tested += key.numel()
        for make in (DynamicLayer, lambda: DynamicSlidingWindowLayer(64)):
            full, thin = make(), make()
            thin.update = partial(update, thin, thin.update, layout)
            for length in (52, 11, 1, 6, 103, 1, 5):
                key, value = data(batch, length), data(batch, length)
                a, b = full.update(key, value)
                x, y = thin.update(key, value)
                if (not exact(a, x) or not exact(b, y) or not exact(full.keys, layout.unpack(thin.keys))
                        or not exact(full.values, thin.values) or full.get_seq_length() != thin.get_seq_length()
                        or full.get_mask_sizes(1) != thin.get_mask_sizes(1)):
                    raise ValueError("Packing changed native prefill, append, or sliding eviction on the signed fixture")
                tested += a.numel()
    return {"bitwise_key_values": tested, "signed_zero_axes": layout.drop.numel(), "packed_words": layout.stored_width}


def compare(reference, candidate, layout):
    ref_row, (ref_scores, ref_cache) = reference
    new_row, (new_scores, new_cache) = candidate
    if (ref_row["delivered"] != new_row["delivered"] or len(ref_scores) != native.STEPS or len(ref_cache.layers) != 64
            or not all(exact(a, b) for a, b in zip(ref_scores, new_scores, strict=True))):
        raise ValueError("Signed key storage changed original full BF16 logits or actual delivery")
    key_count = value_count = poszero = negzero = 0
    for ref, actual, restored, spec in zip(ref_cache.layers, new_cache.layers, layout.key_bits(new_cache),
                                          layout.layouts, strict=True):
        if (not exact(ref.keys, restored) or not exact(ref.values, actual.values)
                or ref.get_seq_length() != actual.get_seq_length() or ref.get_mask_sizes(1) != actual.get_mask_sizes(1)):
            raise ValueError("Signed key storage changed effective native K/V tensor bytes or cache policy")
        key_count += ref.keys.numel()
        value_count += ref.values.numel()
        zeros = ref.keys.transpose(1, 2).flatten(-2).view(torch.int16).index_select(-1, spec.drop)
        poszero += int((zeros == 0).sum())
        negzero += int((zeros == -32768).sum())
        if not (zeros == 0).logical_or(zeros == -32768).all():
            raise ValueError("A removed RoPE coordinate is not an exact signed zero")
    if not poszero or not negzero:
        raise ValueError("The actual witness must include both signed zero bit patterns")
    raw, encoded = kv_bytes(ref_cache), kv_bytes(new_cache)
    return {"all_exact": True, "key_values": key_count, "value_values": value_count,
            "logits_values": sum(v.numel() for v in ref_scores), "positive_zero_keys": poszero,
            "negative_zero_keys": negzero, "dense_cache": raw, "encoded_cache": encoded,
            "resident_cache_bytes_saved": raw["storage"] - encoded["storage"],
            "resident_cache_pct_saved": 100 * (1 - encoded["storage"] / raw["storage"]),
            "delivered": ref_row["delivered"]}


@torch.inference_mode()
def run(out, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, device)
    shared.save(out / "signed_fixture.json", synthetic(device, plan["seed"]))
    devices = [device, device]
    model = graph.release.load_candidate(graph.PACKAGE, devices)
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("The qualified physical checkpoint did not load")
    print("Fully qualified exact row archive is resident", flush=True)
    results, outcomes, parity = {}, {}, {}
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        layout = SignedKeyCache(model)
        shared.save(out / "layout.json", {"heads": layout.layouts[0].heads, "dim": layout.layouts[0].width,
                    "layers": [{"layer": i, "kept": spec.keep.numel(), "signed_zero": spec.drop.numel(),
                                "sign_words": spec.words, "packed_width": spec.stored_width}
                               for i, spec in enumerate(layout.layouts)]})

        def request(prefix, compressed, audit=False):
            forward = model.forward
            cache = layout.create() if compressed else DynamicCache(config=model.config)

            def wrapped(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return forward(*args, **kwargs)

            with patch.object(model, "forward", wrapped), runtime.active(prefix.shape[0], readout=True):
                return native.stream(model, prefix, [device], audit=audit)

        for key, case in plan["cases"].items():
            prefix = torch.tensor(case["ids"], device=device)
            reference, candidate = (request(prefix, use, audit=True) for use in (False, True))
            parity[key] = compare(reference, candidate, layout)
            expected = reference[0]["delivered"]
            del reference, candidate
            shared.save(out / "parity.json", parity)
            print(key, "verified exact and saved", parity[key]["resident_cache_bytes_saved"], "cache bytes", flush=True)
            if not case["timed"]:
                continue
            rows = []
            for order in ORDERS:
                trial = {}
                for arm in order:
                    row, _ = request(prefix, arm == "exact_signed_key")
                    if row["delivered"] != expected:
                        raise ValueError("Cache timing run changed the actual IDs")
                    trial[arm] = row
                rows.append({"order": order, "arms": trial})
                print(key, len(rows), {arm: round(v["request_ms"], 2) for arm, v in trial.items()}, flush=True)
            results[key] = rows
            rng = np.random.default_rng(plan["seed"])
            outcomes[key] = {}
            for metric in native.MEASURES:
                values = [[r["arms"][a][metric] for a in ARMS] for r in rows]
                aa = native.bootstrap_percent([100 * (a / b - 1) for a, b, c in values], rng, plan["draws"])
                ab = native.bootstrap_percent([100 * (2 * c / (a + b) - 1) for a, b, c in values], rng, plan["draws"])
                outcomes[key][metric] = {"ms": dict(zip(ARMS, map(median, zip(*values, strict=True)), strict=True)),
                                         "aa": aa, "aa_pass": max(map(abs, aa["ci95_pct"])) <= plan["aa_bound_pct"],
                                         "exact_vs_dense_pct": ab}
            shared.save(out / "rounds.json", results)
            shared.save(out / "timing.json", outcomes)
    shared.save(out / "outcome.json", {"all_shapes_exact": True, "timed_shapes": len(outcomes),
                                       "pins": {name: shared.sha256(out / name) for name in
                                                ("protocol.json", "layout.json", "parity.json", "timing.json")}})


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
