"""Count actual CUDA launches for one append using physical 32B gain masks."""

import argparse
import fcntl
from functools import partial
from pathlib import Path

import bench_olmo32b_fused_signed_key_cache as experiment
import torch
from olmo32b_exact_signed_key_cache import KeyLayout, update
from olmo32b_fused_signed_key_cache import FusedLayer
from safetensors import safe_open
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile
from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer


def physical_layout(layer, device):
    release, checkpoint = experiment.graph.release, experiment.graph.PACKAGE
    index = experiment.base.read(checkpoint / release.first.INDEX)["weight_map"]
    descriptor = experiment.base.read(checkpoint / "overlay.json")
    manifest = experiment.base.read(checkpoint / release.MANIFEST)
    name = f"model.layers.{layer}.self_attn.k_norm.weight"
    source = checkpoint / index[name]
    fingerprint = experiment.shared.sha256(source)
    if fingerprint != manifest["files"][source.name]:
        raise ValueError("Physical gain shard no longer matches the qualified model")
    positions = descriptor["projections"]["k"][layer]["keep"]
    with safe_open(source, framework="pt", device="cpu") as shard:
        packed = shard.get_tensor(name)
        gain = torch.zeros(1024, dtype=torch.bfloat16)
        gain[positions] = packed
    return KeyLayout(gain.to(device), 8, 128), {"file": str(source), "sha256": fingerprint, "tensor": name}


def trace(step, shape, device):
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as captured:
        key, value = step(*shape)
        torch.cuda.synchronize(device)
    events = [event for event in captured.events() if event.device_type == DeviceType.CUDA]
    return key, value, [{"name": event.name, "duration_us": event.device_time_total} for event in events]


def run(device, output):
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(69931)
    reports = {}
    for layer, batch, length, window in ((0, 1, 3584, 4096), (0, 2, 1280, 4096), (0, 1, 4608, 4096)):
        layout, source = physical_layout(layer, device)

        def fixture(tokens, batch, layout):
            shape = (batch, tokens, 8, 128)
            key = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)
            values = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)
            signs = torch.randint(0, 2, (batch, tokens, layout.drop.numel()), device=device,
                                  dtype=torch.int16, generator=gen)
            key.view(torch.int16).flatten(-2).index_copy_(-1, layout.drop.long(), signs * -32768)
            return key.transpose(1, 2), values.transpose(1, 2)

        prefill = fixture(length, batch, layout)
        token = fixture(1, batch, layout)
        build = DynamicLayer if window is None else partial(DynamicSlidingWindowLayer, window)
        old, new = build(), build()
        old.update = partial(update, old, old.update, layout)
        new.update = FusedLayer(new, layout, length, 2)
        for stream in (old, new):
            stream.update(*prefill)
            stream.update(*token)
        a, b, left = trace(old.update, token, device)
        c, d, right = trace(new.update, token, device)
        if (not experiment.signed.exact(a, c) or not experiment.signed.exact(b, d) or len(left) < 4
                or len(right) != 1 or "_append_and_restore" not in right[0]["name"]):
            raise ValueError(f"Unexpected physical layout, dispatch or exactness for {(batch, length)}")
        reports[f"b{batch}_{length}"] = {"source": source, "reference": left, "fused": right,
                                         "key_value_bits_equal": True}
        print(f"B{batch} {length}", [k["name"].split("(")[0] for k in left], right, flush=True)
    experiment.shared.save(output, {"device": str(device), "scope": "Actual CUDA kernel launches of one update on "
                                     "deterministic synthetic input with strict physical layer gain mask",
                                     "source_sha256": {str(p): experiment.shared.sha256(p) for p in
                                                       (Path(__file__), Path("scripts/olmo32b_fused_signed_key_cache.py"))},
                                     "cases": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--output", type=Path, default=experiment.OUT / "kernel_dispatch.json")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (experiment.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"), args.output)
