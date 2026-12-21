"""Check actual 32B logits on both sides of successive global cache expansions."""

import argparse
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_bounded_sliding_reserve as parent
import torch
from olmo32b_bounded_sliding_reserve import RebasedSlidingLayer
from olmo32b_geometric_full_reserve import GeometricallyBoundedSignedKeyCache, GeometricFullLayer
from olmo32b_hooked_sliding_split import HookedSlidingSplit
from transformers.cache_utils import DynamicCache

OUT = parent.OUT / "geometry_full" / "global_growth_witness"
STEPS = 129


def freeze(out, device):
    source = parent.OUT / "b1_12288"
    prior = parent.base.read(source / "outcome.json")
    if (not prior["all_shapes_exact"] or any(parent.shared.sha256(source / file) != digest
                                            for file, digest in prior["pinned_files"].items())):
        raise ValueError("Use the unchanged and independently qualified long prompt")
    plan = parent.base.read(source / "protocol.json")
    files = (Path(__file__), Path("scripts/olmo32b_geometric_full_reserve.py"), source / "outcome.json")
    frozen = {"documents": plan["documents"], "prefix_ids": plan["prefix_ids"], "device": str(device),
              "advertised_continuation": 4_096, "forced_fallback_reserve": 69, "delivered_steps": STEPS,
              "physical_parameters": plan["physical_parameters"], "sliding_span": 8, "full_initial_span": 64,
              "pinned_sources": {str(path): parent.shared.sha256(path) for path in files},
              "scope": "The same frozen 12,288 token PG-19 request, 129 native greedy host deliveries. "
                       "Require all 16 full layers to expand at both 64 and 128 appends, and all layers to "
                       "exit the fused path at the separately declared 69-item quota."}
    if (out / "protocol.json").exists():
        raise ValueError("Use a fresh receipt directory")
    parent.shared.save(out / "protocol.json", frozen)
    return frozen


@torch.inference_mode()
def run(out, device):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, device)
    model = parent.graph.release.load_candidate(parent.graph.PACKAGE, [device, device])
    if sum(p.numel() for p in model.parameters()) != plan["physical_parameters"]:
        raise ValueError("The physical model changed")
    prefix = torch.tensor(plan["prefix_ids"], device=device)
    with parent.shared.olmo_layer_rope(model), patch.object(parent.native, "STEPS", STEPS):
        runtime = parent.graph.ExactSharedRuntime(model)
        hook = HookedSlidingSplit(model)
        layouts = GeometricallyBoundedSignedKeyCache(model)

        def witness(reserve):
            forward = model.forward
            cache = (layouts.create(prefix.shape[1], reserve, span=plan["sliding_span"]) if reserve
                     else DynamicCache(config=model.config))
            initial = hook.masked_graphs

            def inject(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return forward(*args, **kwargs)

            with patch.object(model, "forward", inject), runtime.active(1, readout=True), \
                    hook.active(runtime.blocks.split[1]):
                output = parent.native.stream(model, prefix, [device], audit=True)
            a = [layer.update for layer in cache.layers if type(layer.update) is RebasedSlidingLayer]
            b = [layer.update for layer in cache.layers if type(layer.update) is GeometricFullLayer]
            active_steps = min(STEPS - 1, reserve) if reserve else STEPS - 1
            row = dict(sliding_rebases=sum(fn.rebases for fn in a), full_rebases=sum(fn.rebases for fn in b),
                       hooked_sliding_calls=hook.masked_graphs - initial,
                       appends=sum(fn.appends for fn in (*a, *b)))
            if reserve and (len(a) != 48 or len(b) != 16 or row["appends"] != 64 * active_steps
                            or row["sliding_rebases"] != 48 * (min(STEPS - 1, reserve - 1) // plan["sliding_span"])
                            or row["full_rebases"] != (16 if reserve == 69 else 32)):
                raise ValueError(f"Unexpected real-model physical growth: {row}")
            if row["hooked_sliding_calls"] != 48 * active_steps:
                raise ValueError("The witness left the registered split-graph route")
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            return output, row

        reference, _ = witness(None)
        findings = {}
        for name, quota in (("geometric", plan["advertised_continuation"]),
                            ("forced_fallback", plan["forced_fallback_reserve"])):
            output, events = witness(quota)
            findings[name] = {"events": events, "exact": parent.signed.compare(reference, output, layouts)}
            del output
            parent.shared.save(out / "exactness.json", findings)
            print(name, events, "complete BF16 logits, K/V and IDs exact", flush=True)
    parent.shared.save(out / "outcome.json", {"all_exact": True, "pinned_files": {
        name: parent.shared.sha256(out / name) for name in ("protocol.json", "exactness.json")
    }})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(exist_ok=True, parents=True)
    with (parent.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, torch.device(f"cuda:{args.gpu}"))
