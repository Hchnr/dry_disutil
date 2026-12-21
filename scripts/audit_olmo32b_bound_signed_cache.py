"""Check compiled append binding and its host submission time."""

import argparse
import fcntl
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import bench_olmo32b_shared_sliding_bias as experiment
import torch
from olmo32b_bound_signed_key_cache import BoundSignedLayer
from olmo32b_exact_signed_key_cache import KeyLayout
from olmo32b_fused_signed_key_cache import FusedLayer
from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer


@torch.inference_mode()
def run(device, output):
    torch.cuda.set_device(device)
    rng = torch.Generator(device=device).manual_seed(43496)
    checks, times = [], {}
    for batch, length, window in ((1, 4608, 4096), (2, 4608, 4096), (1, 3584, None), (2, 1280, 4096)):
        for zeros in (84, 173):
            gain = torch.ones((8, 128), device=device, dtype=torch.bfloat16)
            pairs = torch.randperm(8 * 64, device=device, generator=rng)[:zeros]
            index = pairs // 64 * 128 + pairs % 64
            gain.flatten()[index] = gain.flatten()[index + 64] = 0
            layout = KeyLayout(gain, 8, 128)
            drop = layout.drop.long()

            def samples(tokens):
                value = torch.randn((batch, tokens, 8, 128), device=device, dtype=torch.bfloat16, generator=rng)
                bits = torch.randint(0, 2, (batch, tokens, layout.drop.numel()), device=device,
                                     dtype=torch.int16, generator=rng)
                key = value.clone()
                key.view(torch.int16).flatten(-2).index_copy_(-1, drop, bits * -32768)
                return key.transpose(1, 2), value.transpose(1, 2)

            def build(constructor, reserve):
                layer = DynamicLayer() if window is None else DynamicSlidingWindowLayer(window)
                layer.update = constructor(layer, layout, length, reserve)
                return layer

            prefix = samples(length)
            old, bound = build(FusedLayer, 23), build(BoundSignedLayer, 23)
            native_exact = experiment.signed.exact
            for step in range(25):
                data = prefix if step == 0 else samples(1)
                a, b = old.update(*data)
                c, d = bound.update(*data)
                if (not native_exact(a, c) or not native_exact(b, d) or not native_exact(old.keys, bound.keys)
                        or not native_exact(old.values, bound.values) or old.get_mask_sizes(1) != bound.get_mask_sizes(1)):
                    raise ValueError(f"Bound physical key update diverged at step {step}")
            if bound.update.enabled or not 19 <= bound.update.bound_launches <= 22:
                raise ValueError("The comparison did not exercise stable launcher reuse and natural fallback")
            checks.append({"batch": batch, "length": length, "window": window, "zero_planes": zeros,
                           "bound_appends_before_fallback": bound.update.bound_launches, "bitwise_equal": True})
            if (batch, length, zeros) != (1, 4608, 173):
                continue
            token = samples(1)
            rows = []
            for repeat in range(10):
                constructors = (FusedLayer, BoundSignedLayer) if repeat % 2 == 0 else (BoundSignedLayer, FusedLayer)
                trial = {}
                for constructor in constructors:
                    layer = build(constructor, 128)
                    layer.update(*prefix)
                    for _ in range(4):
                        layer.update(*token)
                    torch.cuda.synchronize(device)
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    cpu = perf_counter_ns()
                    for _ in range(96):
                        layer.update(*token)
                    submission = perf_counter_ns() - cpu
                    end.record()
                    end.synchronize()
                    trial[constructor.__name__] = {"host_submit_us": submission / 96_000,
                                                   "cuda_queue_us": 1000 * start.elapsed_time(end) / 96}
                rows.append(trial)
            times = {key: {field: median(row[key][field] for row in rows) for field in rows[0][key]}
                     for key in rows[0]}
    files = (Path(__file__), Path("scripts/olmo32b_bound_signed_key_cache.py"),
             Path("scripts/olmo32b_fused_signed_key_cache.py"))
    experiment.shared.save(output, {"device": str(device), "trials": rows, "fixtures": checks, "median": times,
                                   "source_sha256": {str(p): experiment.shared.sha256(p) for p in files}})
    print(times, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--output", type=Path, default=experiment.OUT / "bound_launch_micro.json")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (experiment.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"), args.output)
