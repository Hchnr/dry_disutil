"""Add capped physical growth for the full-attention layers in the long-cache trial."""

import argparse
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_bounded_sliding_reserve as parent
import torch
from olmo32b_exact_signed_key_cache import KeyLayout
from olmo32b_geometric_full_reserve import (
    DEFAULT_FULL_SPAN,
    GeometricallyBoundedSignedKeyCache,
    GeometricFullLayer,
)
from tokenizers import Tokenizer
from transformers.cache_utils import DynamicLayer

OUT = parent.OUT / "geometry_full"


def check_global_boundary(device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    gain = torch.ones((8, 128), device=device, dtype=torch.bfloat16)
    gain[:4, :29] = gain[:4, 64:93] = 0
    layout = KeyLayout(gain, 8, 128)
    ref, compact = DynamicLayer(), DynamicLayer()
    compact.update = GeometricFullLayer(compact, layout, 143, 129, 8)
    capacities, values = [], 0
    for count in (143, *((1,) * 131), 3, 1):
        key = torch.randn((2, count, 8, 128), device=device, dtype=torch.bfloat16, generator=generator)
        value = key.clone()
        signs = torch.randint(0, 2, (2, count, layout.drop.numel()), dtype=torch.int16,
                              device=device, generator=generator)
        key.view(torch.int16).flatten(-2).index_copy_(-1, layout.drop.long(), signs * -32768)
        key, value = key.transpose(1, 2), value.transpose(1, 2)
        real, real_v = ref.update(key, value)
        actual, actual_v = compact.update(key, value)
        if (not parent.signed.exact(real, actual) or not parent.signed.exact(real_v, actual_v)
                or not parent.signed.exact(ref.keys, layout.unpack(compact.keys))
                or not parent.signed.exact(ref.values, compact.values)
                or ref.get_seq_length() != compact.get_seq_length()):
            raise ValueError("An actual full-cache growth boundary changed BF16 K or V")
        if compact.update.enabled and (not capacities or capacities[-1] != compact.update.capacity):
            capacities.append(compact.update.capacity)
        values += real.numel() + real_v.numel() + ref.keys.numel() + ref.values.numel()
    expected = [143 + extra for extra in (8, 16, 32, 64, 128, 129)]
    if capacities != expected or compact.update.rebases != 5 or hasattr(compact.update, "packed"):
        raise ValueError("Wrong full-attention expansion or exact-quota fallback")
    return {"retained_and_visible_values": values, "initial_span": 8, "full_capacities": capacities,
            "rebases": compact.update.rebases, "fallback_occurred": True}


def run(out, batch, device):
    freeze, fixtures = parent.freeze, parent.check_boundaries

    def freeze_geometry(directory, count, accelerator):
        plan = freeze(directory, count, accelerator)
        plan["full_initial_span"] = DEFAULT_FULL_SPAN
        plan["scope"] += (" In bounded_signed only, start the full-attention tail at 64 entries and grow "
                          "geometrically within the same 4,096-item logical quota. Recheck geometric growth "
                          "beyond the short timed generation with a full-window BF16 fixture.")
        if count == 2:
            prior = parent.base.read(parent.read_prior(1) / "protocol.json")
            excluded = set(plan["prior_documents_skipped"])
            excluded.update(doc for case in prior["cases"].values() for doc in case["documents"])
            tokenizer = Tokenizer.from_file(str(parent.graph.PACKAGE / "tokenizer.json"))
            rows = []
            for row in parent.native.read_jsonl(parent.DATA):
                if row["id"] in excluded:
                    continue
                ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
                if len(ids) >= plan["context_tokens"]:
                    rows.append((row["id"], ids[:plan["context_tokens"]]))
                if len(rows) == 2:
                    break
            if len(rows) != 2 or rows[0][1] == rows[1][1]:
                raise ValueError("Require two distinct documents absent from all prior released request shapes")
            plan["prior_documents_skipped"] = sorted(excluded)
            plan["documents"], plan["prefix_ids"] = map(list, zip(*rows, strict=True))
            plan["scope"] += " Exclude the earlier short-window witnesses too for the B2 geometry run."
        sources = (Path(__file__), Path("scripts/olmo32b_geometric_full_reserve.py"))
        plan["pinned_sources"].update({str(path): parent.shared.sha256(path) for path in sources})
        parent.shared.save(directory / "protocol.json", plan)
        return plan

    def check_geometry(accelerator, seed):
        return {"sliding": fixtures(accelerator, seed), "global": check_global_boundary(accelerator, seed)}

    with patch.object(parent, "BoundedSlidingSignedKeyCache", GeometricallyBoundedSignedKeyCache), \
            patch.object(parent, "freeze", freeze_geometry), patch.object(parent, "check_boundaries", check_geometry):
        parent.run(out, batch, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(1, 2), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    destination = args.output or OUT / f"b{args.batch}_{parent.LENGTHS[args.batch]}"
    destination.mkdir(exist_ok=True, parents=True)
    with (parent.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(destination, args.batch, torch.device(f"cuda:{args.gpu}"))
