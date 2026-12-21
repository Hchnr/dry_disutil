"""Distinguish numerical drift and cache ownership in native prefill capture."""

import argparse
import gc
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers.cache_utils import DynamicCache

from bench_fixed_olmo_prefill import MASK, cases, input_tensor
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan

from drydistill.bpe_visibility import VisibleBPE
from drydistill.olmo_prefill_graph import FixedOlmoPrefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def distance(expected, actual):
    square = size = max_error = 0.
    for a, b in zip(expected, actual, strict=True):
        x, y = a.float(), b.float()
        delta = y - x
        square += float(delta.square().sum())
        size += float(x.square().sum())
        max_error = max(max_error, float(delta.abs().max()))
    return {"max_abs": max_error, "relative_l2": math.sqrt(square / max(size, 1e-30))}


def kv(cache):
    return tuple(x for layer in cache.layers for x in (layer.keys, layer.values))


def pair(a, b, cache_a, cache_b):
    return {"logits": distance((a,), (b,)), "keys_and_values": distance(kv(cache_a), kv(cache_b))}


@torch.inference_mode()
def run(device_name, output):
    if output.exists():
        raise FileExistsError(output)
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    path = MASK / "plan.json"
    frozen = source_plan(path)
    spec = frozen["models"]["ascii"]
    checkpoint = Path(spec["path"])
    if any(file_hash(checkpoint / name) != sha for name, sha in spec["files"].items()):
        raise ValueError("Unexpected checkpoint or tokenizer bytes")
    model = load_checkpoint(checkpoint, device)
    tok = {"student": VisibleBPE.from_pretrained(checkpoint),
           "teacher": Tokenizer.from_file(str(Path(frozen["models"]["teacher"]["path"]) / "tokenizer.json"))}
    original = json.loads((MASK / "native_device_pairs.json").read_text())
    report = {"device": device_name, "plan_sha256": file_hash(path), "script_sha256": file_hash(Path(__file__)),
              "implementation_sha256": file_hash(Path("src/drydistill/olmo_prefill_graph.py")), "requests": []}
    for item in cases(frozen, original, tok, (1,)):
        ids = input_tensor(model, item["ids"]["student"], 1, device)
        plan = FixedOlmoPrefill(model, ids)
        with olmo_layer_rope(model):
            native = model(ids, use_cache=True, logits_to_keep=1)
            repeated = model(ids, use_cache=True, logits_to_keep=1)
            cache = DynamicCache(config=model.config)
            empty = torch.empty(0, device=device, dtype=model.dtype)
            for layer in cache.layers:
                layer.lazy_initialization(empty, empty)
            seeded = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        logits, first = plan(ids)
        saved = tuple(t.clone() for t in kv(first))
        changed = ids.clone()
        changed[:, -1] = (changed[:, -1] + 1) % model.config.vocab_size
        _, second = plan(changed)
        independent = set(t.data_ptr() for t in kv(first)).isdisjoint(
            {t.data_ptr() for t in (*kv(second), *kv(plan.output.past_key_values))}
        )
        second.reset()
        resumed_logits, resumed = plan(ids)
        row = {"locale": item["locale"], "byte_limit": item["byte_limit"], "tokens": ids.shape[1],
               "ordinary_repeat": pair(native.logits, repeated.logits, native.past_key_values, repeated.past_key_values),
               "ordinary_vs_seeded_eager": pair(native.logits, seeded.logits, native.past_key_values, seeded.past_key_values),
               "seeded_eager_vs_full_graph": pair(seeded.logits, logits, seeded.past_key_values, first),
               "full_graph_repeated_after_reset": pair(logits, resumed_logits, first, resumed),
               "first_request_unchanged_after_other_replay_and_reset": all(torch.equal(x, y) for x, y in zip(saved, kv(first), strict=True)),
               "native_cache_and_graph_leases_own_disjoint_allocations": independent}
        report["requests"].append(row)
        dump(output, report)
        print(row, flush=True)
        del plan, first, second, resumed, native, repeated, seeded, saved
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.device, args.output)
