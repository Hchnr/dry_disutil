"""Audit long real prompts, physically bounded sliding reserve and matching graphs."""

import argparse
import fcntl
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo32b_shared_sliding_bias as parent
import numpy as np
import torch
from olmo32b_bounded_sliding_reserve import BoundedSlidingSignedKeyCache, RebasedSlidingLayer
from olmo32b_exact_signed_key_cache import KeyLayout
from olmo32b_folded_masked_sdpa import FoldedSlidingAttention
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from olmo32b_hooked_sliding_split import HookedSlidingSplit
from tokenizers import Tokenizer
from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer

from drydistill.compact_cache import kv_bytes

base, graph, native, shared, signed = parent.base, parent.graph, parent.native, parent.shared, parent.signed
OUT = parent.OUT / "bounded_long_reserve"
DATA = Path("data/pg19_long/wiki_pg19_test.jsonl")
ARMS = ("graph_dense_a", "graph_dense_b", "folded_signed", "graph_signed", "bounded_signed")
CYCLE = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*CYCLE, *(tuple(reversed(row)) for row in CYCLE))
PAIRINGS = (("graph_dense_a", "graph_dense_b"), ("graph_signed", "graph_dense"),
            ("bounded_signed", "graph_dense"), ("bounded_signed", "graph_signed"),
            ("bounded_signed", "folded_signed"))
LENGTHS = {1: 12_288, 2: 8_192}
RESERVE = 4_096
SPAN = 8
FALLBACK = 5


def read_prior(batch):
    report = parent.OUT / "native_hook_graph" / f"batch{batch}"
    receipt = base.read(report / "outcome.json")
    if (not receipt["all_shapes_exact"] or receipt["physical_parameters"] != graph.release.TARGET
            or any(shared.sha256(report / name) != h for name, h in receipt["pins"].items())):
        raise ValueError(f"Unqualified prior comparison: {report}")
    return report


def freeze(out, batch, device):
    witnesses = [read_prior(i) for i in (1, 2)]
    exclude = set(base.read(witnesses[1] / "protocol.json")["documents"])
    tokenizer_path = graph.PACKAGE / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    documents = []
    for row in native.read_jsonl(DATA):
        if row["id"] in exclude:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if len(ids) >= min(LENGTHS.values()):
            documents.append((row["id"], ids))
    single = next((identity, ids) for identity, ids in documents if len(ids) >= LENGTHS[1])
    pairs = [item for item in documents if item[0] != single[0]][:2]
    chosen = [single] if batch == 1 else pairs
    length = LENGTHS[batch]
    ids = [tokens[:length] for _, tokens in chosen]
    if len(ids) != batch or len({tuple(row) for row in ids}) != batch:
        raise ValueError("Each case requires its own distinct held-out PG-19 documents")
    root = Path("scripts")
    sources = [DATA, tokenizer_path, Path(__file__), graph.PACKAGE / graph.release.MANIFEST,
               root / "olmo32b_bounded_sliding_reserve.py", root / "olmo32b_fused_signed_key_cache.py",
               root / "olmo32b_hooked_sliding_split.py", root / "olmo32b_shared_sliding_bias.py",
               root / "olmo32b_folded_masked_sdpa.py", Path("src/drydistill/olmo_rope.py"),
               Path(native.__file__), Path(signed.__file__), *(r / "outcome.json" for r in witnesses)]
    props = torch.cuda.get_device_properties(device)
    plan = {"documents": [identity for identity, _ in chosen], "prior_documents_skipped": sorted(exclude),
            "prefix_ids": ids, "batch": batch, "context_tokens": length, "device": str(device),
            "accelerator": props.name, "device_memory_bytes": props.total_memory,
            "physical_parameters": graph.release.TARGET, "advertised_continuation": RESERVE,
            "delivered_steps": native.STEPS, "sliding_span": SPAN, "forced_fallback_reserve": FALLBACK,
            "order": ORDERS, "comparisons": PAIRINGS, "seed": 20261220, "draws": 10_000, "aa_bound_pct": 5,
            "scope": "Take the first PG-19 test document supporting 12,288 tokens for B1. Take the first two other "
                     "documents supporting 8,192 for B2. Exclude the previous runtime documents in either case. "
                     "Same BF16 resident checkpoint, attention graphs and native KV semantics. All signed arms "
                     "advertise 4,096 additional cache entries with 24 actual deliveries. Bound only the extra "
                     "sliding allocation, preserving global capacity and release semantics. Folded signed is the "
                     "previous decode graph route. Dense A/A uses the same hooked graph as both new signed routes.",
            "pinned_sources": {str(p): shared.sha256(p) for p in sources}}
    if (out / "protocol.json").exists():
        raise ValueError("Use a fresh receipt directory")
    shared.save(out / "protocol.json", plan)
    return plan


def summary(rounds, plan):
    rng = np.random.default_rng(plan["seed"])
    report = {}
    for metric in (*native.MEASURES, "cache_bytes", "allocator_peak_delta_bytes"):
        rows = [{arm: trial["arms"][arm][metric] for arm in ARMS} for trial in rounds]
        for row in rows:
            row["graph_dense"] = (row["graph_dense_a"] + row["graph_dense_b"]) / 2
        paired = {f"{left}_vs_{right}": native.bootstrap_percent(
            [100 * (row[left] / row[right] - 1) for row in rows], rng, plan["draws"],
        ) for left, right in PAIRINGS}
        report[metric] = {"median": {name: median(row[name] for row in rows) for name in rows[0]},
                          "paired": paired, "aa_gate": all(abs(value) <= plan["aa_bound_pct"] for value in
                               paired["graph_dense_a_vs_graph_dense_b"]["ci95_pct"])}
    return report


def check_boundaries(device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    gain = torch.ones((8, 128), device=device, dtype=torch.bfloat16)
    gain[:4, :29] = gain[:4, 64:93] = 0
    layout = KeyLayout(gain, 8, 128)

    def sample(batch, count):
        key = torch.randn((batch, count, 8, 128), device=device, dtype=torch.bfloat16, generator=generator)
        value = key.clone()
        sign = torch.randint(0, 2, (batch, count, layout.drop.numel()), dtype=torch.int16,
                             device=device, generator=generator)
        key.view(torch.int16).flatten(-2).index_copy_(-1, layout.drop.long(), sign * -32768)
        return key.transpose(1, 2), value.transpose(1, 2)

    tests = []
    for batch, prefix, after in ((1, 3, (1,) * 41), (1, 63, (1,) * 41),
                                 (2, 64, (1,) * 41), (2, 161, (1,) * 12 + (3, 1, 2))):
        ref, compact = DynamicSlidingWindowLayer(64), DynamicSlidingWindowLayer(64)
        compact.update = RebasedSlidingLayer(compact, layout, prefix, 37, 5)
        checked = 0
        for index, count in enumerate((prefix, *after)):
            key, value = sample(batch, count)
            received, received_v = ref.update(key, value)
            actual, actual_v = compact.update(key, value)
            if (not signed.exact(received, actual) or not signed.exact(received_v, actual_v)
                    or not signed.exact(ref.keys, layout.unpack(compact.keys))
                    or not signed.exact(ref.values, compact.values)
                    or ref.get_seq_length() != compact.get_seq_length()
                    or ref.get_mask_sizes(1) != compact.get_mask_sizes(1)):
                raise ValueError(f"Rebase changed native visible or stored BF16 values in fixture index {index}")
            if compact.update.enabled and compact.update.capacity > 63 + 5:
                raise ValueError("The physical recurrent window crossed its slot bound")
            checked += received.numel() + received_v.numel() + ref.keys.numel() + ref.values.numel()
        tests.append({"batch": batch, "prompt_tokens": prefix, "checks": len(after) + 1,
                      "retained_and_visible_values": checked, "rebases": compact.update.rebases,
                      "fallback_occurred": not hasattr(compact.update, "packed")})
    return tests


@torch.inference_mode()
def run(out, batch, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, batch, device)
    print(f"Frozen {plan['context_tokens']} tokens in documents {plan['documents']}", flush=True)
    shared.save(out / "boundary_checks.json", check_boundaries(device, plan["seed"]))
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("The complete physical checkpoint changed")
    prefix = torch.tensor(plan["prefix_ids"], device=device)
    steps = native.STEPS - 1
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        folded, hooked = FoldedSlidingAttention(model), HookedSlidingSplit(model)
        standard = FusedSignedKeyCache(model)
        bounded = BoundedSlidingSignedKeyCache.from_signed(standard)

        def request(arm, *, proof=False, reserve=RESERVE, span=SPAN):
            compressed = arm.endswith("signed")
            if arm == "bounded_signed":
                cache = bounded.create(prefix.shape[1], reserve, span=span)
            elif compressed:
                cache = standard.create(prefix.shape[1], reserve)
            else:
                cache = DynamicCache(config=model.config)
            forward = model.forward
            graph_on = arm != "folded_signed"
            path = hooked if graph_on else folded
            old_graphs, old_folds = runtime.counts, path.calls
            old_masked, old_bias = hooked.masked_graphs, hooked.conversions

            def inject(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return forward(*args, **kwargs)

            context = hooked.active(runtime.blocks.split[batch]) if graph_on else folded.active()
            with patch.object(model, "forward", inject), runtime.active(batch, readout=True), context:
                result = native.stream(model, prefix, [device], audit=proof)
            row = result[0]
            row.update(folds=path.calls - old_folds, hook_replays=hooked.masked_graphs - old_masked,
                       bias_conversions=hooked.conversions - old_bias, cache_bytes=kv_bytes(cache)["storage"],
                       allocator_peak_delta_bytes=row["peak_request_extra_bytes"][0],
                       split_counts=[end - start for end, start in zip(runtime.counts, old_graphs, strict=True)])
            counts = {attr: sum(getattr(layer.update, attr, 0) for layer in cache.layers)
                      for attr in ("appends", "rebases", "rebase_bytes")}
            row.update(counts)
            active_steps = min(steps, reserve) if compressed else steps
            expected_folds = 48 * active_steps
            expected_hooks = expected_folds if graph_on else 0
            first_split = 3 + 2 * (batch - 1)
            expected_split = 16 * steps + expected_hooks
            if (row["folds"] != expected_folds or row["hook_replays"] != expected_hooks
                    or row["bias_conversions"] != (active_steps if graph_on else 0)
                    or row["split_counts"][first_split:first_split + 2] != [expected_split, expected_split]
                    or row["appends"] != (64 * active_steps if compressed else 0)
                    or row["rebases"] != (48 * (min(steps, reserve - 1) // span) if arm == "bounded_signed" else 0)):
                shared.save(out / "unexpected_dispatch.json", {"arm": arm, "reserve": reserve, "observed": row})
                raise ValueError(f"Timing or parity left the registered route: {arm}")
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            return result

        reference = request(ARMS[0], proof=True)
        expected_ids = reference[0]["delivered"]
        parity = {}
        for arm in (*ARMS[1:], "bounded_fallback"):
            result = (request("bounded_signed", reserve=FALLBACK, span=2, proof=True)
                      if arm == "bounded_fallback" else request(arm, proof=True))
            audit = (signed.compare(reference, result, standard) if not arm.startswith("graph_dense")
                     else native.check_exact(reference, result))
            parity[arm] = {"exact": audit, "dense_metrics": reference[0], "candidate_metrics": result[0]}
            del result
            shared.save(out / "parity.json", parity)
            print("Bitwise logits, delivered IDs, effective K/V and masks", arm, flush=True)
        del reference

        rounds = []
        for order in ORDERS:
            trial = {}
            for arm in order:
                trial[arm] = request(arm)[0]
                if trial[arm]["delivered"] != expected_ids:
                    raise ValueError(f"Timed {arm} changed actual generation")
            rounds.append({"order": order, "arms": trial})
            shared.save(out / "rounds.json", rounds)
            print("Round", len(rounds), {arm: round(row["request_ms"], 1) for arm, row in trial.items()}, flush=True)
        shared.save(out / "result.json", summary(rounds, plan))
    shared.save(out / "outcome.json", {"all_shapes_exact": True, "physical_parameters": graph.release.TARGET,
                                       "pinned_files": {name: shared.sha256(out / name) for name in (
                                           "protocol.json", "parity.json", "boundary_checks.json",
                                           "rounds.json", "result.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(1, 2), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    destination = args.output or OUT / f"b{args.batch}_{LENGTHS[args.batch]}"
    destination.mkdir(exist_ok=True, parents=True)
    with (base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(destination, args.batch, torch.device(f"cuda:{args.gpu}"))
