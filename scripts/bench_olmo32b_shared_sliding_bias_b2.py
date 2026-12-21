"""Confirm the same exact signed route on two distinct long PG-19 requests."""

import argparse
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_shared_sliding_bias as single
import torch
from olmo32b_folded_masked_sdpa import FoldedSlidingAttention
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from olmo32b_shared_sliding_bias import SharedSlidingBias
from tokenizers import Tokenizer
from transformers.cache_utils import DynamicCache

base, graph, shared, native = single.base, single.graph, single.shared, single.native
OUT = single.OUT / "long_pg19_batch2"
DATA = Path("data/pg19_long/wiki_pg19_test.jsonl")
TOKENIZER = graph.PACKAGE / "tokenizer.json"
ARMS = ("folded_dense_a", "folded_dense_b", "folded_signed", "bias_signed", "graph_signed", "graph_dense")


def freeze(out, device):
    reader = Tokenizer.from_file(str(TOKENIZER))
    docs, ids = [], []
    count = 4608
    for row in native.read_jsonl(DATA):
        tokens = reader.encode(row["text"], add_special_tokens=False).ids
        if len(tokens) >= count:
            docs.append(row["id"])
            ids.append(tokens[:count])
        if len(ids) == 2:
            break
    if len(ids) != 2 or ids[0] == ids[1] or docs[0] == docs[1]:
        raise ValueError("The B2 comparison requires two distinct real long prefixes")
    parent = single.previous.OUT / "protocol.json"
    original = base.read(parent)
    if ids[0] != original["cases"][single.PRIMARY]["ids"][0]:
        raise ValueError("Keep the original long prefix as the first batch row")
    sources = (Path(__file__), Path(single.__file__), Path("scripts/olmo32b_shared_sliding_bias.py"), parent,
               DATA, TOKENIZER, graph.PACKAGE / graph.release.MANIFEST)
    plan = {"documents": docs, "ids": ids, "device": str(device), "accelerator": torch.cuda.get_device_name(device),
            "steps": original["steps"], "draws": original["draws"], "seed": original["seed"],
            "aa_bound_pct": original["aa_bound_pct"], "physical_parameters": original["physical_parameters"],
            "arms": ARMS, "orders": single.ORDERS, "comparisons": single.PAIRINGS,
            "source_sha256": {str(p): shared.sha256(p) for p in sources},
            "scope": "First two distinct PG-19 test documents with at least 4,608 tokens, in fixed file order. "
                     "Each complete two-row prompt uses the same resident physical model. Repeat dense A/A, "
                     "folded signed, shared bias only, and shared bias plus existing split graphs. Require full "
                     "B2 BF16 and fallback exactness, independently from the B1 long-prefix comparison."}
    if (out / "protocol.json").exists():
        raise ValueError("Choose a fresh receipt path")
    shared.save(out / "protocol.json", plan)
    return plan


@torch.inference_mode()
def run(out, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, device)
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("B2 requires the identical physical checkpoint")
    prefix = torch.tensor(plan["ids"], device=device)
    steps = plan["steps"] - 1
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        folded = FoldedSlidingAttention(model)
        prepared = SharedSlidingBias(model)
        layout = FusedSignedKeyCache(model)

        def request(arm, *, proof=False, reserve=steps):
            before = model.forward
            compressed = arm.endswith("signed")
            masked_graphs = arm.startswith("graph_")
            bias_on = masked_graphs or arm == "bias_signed"
            path = prepared if bias_on else folded
            cache = layout.create(prefix.shape[1], reserve) if compressed else DynamicCache(config=model.config)
            calls = path.calls, prepared.conversions, prepared.masked_graphs
            graphs = runtime.counts

            def forward(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return before(*args, **kwargs)

            scope = prepared.active(runtime.blocks.split[2] if masked_graphs else None) if bias_on else folded.active()
            with patch.object(model, "forward", forward), runtime.active(2, readout=True), scope:
                result = native.stream(model, prefix, [device], audit=proof)
            row = result[0]
            counts = (path.calls, prepared.conversions, prepared.masked_graphs)
            row["dispatch"] = [f - i for i, f in zip(calls, counts, strict=True)]
            row["split"] = [f - i for i, f in zip(graphs, runtime.counts, strict=True)]
            row["signed_appends"] = sum(getattr(layer.update, "appends", 0) for layer in cache.layers)
            prepared_steps = reserve if compressed else steps
            expected = [48 * prepared_steps, prepared_steps if bias_on else 0, 48 * prepared_steps if masked_graphs else 0]
            if row["dispatch"] != expected or row["signed_appends"] != (64 * reserve if compressed else 0):
                raise ValueError(f"B2 dispatch mismatch for {arm}: {row}")
            graph_total = steps * 16 + expected[2]
            if row["split"][5:7] != [graph_total, graph_total]:
                raise ValueError(f"B2 split graph mismatch for {arm}: {row}")
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            return result

        original = request("folded_dense_a", proof=True)
        expected_ids = original[0]["delivered"]
        parity = {}
        for arm in (*ARMS[1:], "after_capacity_fallback"):
            result = request("graph_signed" if arm == "after_capacity_fallback" else arm, proof=True,
                             reserve=5 if arm == "after_capacity_fallback" else steps)
            if arm.endswith("signed") or arm == "after_capacity_fallback":
                entry = single.signed.compare(original, result, layout)
            else:
                entry = native.check_exact(original, result)
            parity[arm] = dict(entry, dispatch=result[0]["dispatch"], split=result[0]["split"],
                               signed_appends=result[0]["signed_appends"])
            del result
            print("B2 bitwise parity", arm, flush=True)
        shared.save(out / "parity.json", parity)
        del original
        rounds = []
        for order in single.ORDERS:
            trial = {}
            for arm in order:
                trial[arm] = request(arm)[0]
                if trial[arm]["delivered"] != expected_ids:
                    raise ValueError(f"The timed B2 arm {arm} changed actual delivery")
            rounds.append({"order": order, "arms": trial})
            shared.save(out / "rounds.json", rounds)
            print("B2 paired round", len(rounds), {arm: round(row["request_ms"], 2) for arm, row in trial.items()},
                  flush=True)
        shared.save(out / "result.json", single.summary(rounds, plan))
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
