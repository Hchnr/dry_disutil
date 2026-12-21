"""Inspect the real SDPA kernels and memory allocations for both masked head layouts."""

import argparse
import fcntl
from functools import partial
from pathlib import Path

import bench_olmo32b_folded_masked_sdpa as experiment
import torch
from olmo32b_folded_masked_sdpa import folded_masked_sdpa
from torch.autograd import DeviceType
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile
from transformers.integrations.sdpa_attention import repeat_kv


def inspect(call, device):
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    output = call()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - base
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as captured:
        witness = call()
        torch.cuda.synchronize(device)
    if not experiment.previous.signed.exact(output, witness):
        raise ValueError("Profiler execution changed a BF16 output")
    kernels = [e.name for e in captured.events() if e.device_type == DeviceType.CUDA]
    operators = sorted({e.name for e in captured.events() if "scaled_dot_product" in e.name})
    return output, {"cuda_launches": len(kernels), "cuda_kernels": kernels,
                    "sdpa_operators": operators, "peak_allocated_increment_bytes": peak}


@torch.inference_mode()
def run(device, out):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device=device).manual_seed(8127)
    cases = {}
    for batch in (1, 2):
        def tensor(shape):
            return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)

        length = 4096
        query = tensor((batch, 40, 1, 128))
        key = tensor((batch, 8, length, 128))
        value = tensor((batch, 8, length + 22, 128))[:, :, :length]
        mask = torch.ones((batch, 1, 1, length), dtype=torch.bool, device=device)
        mask[0, :, :, 1::7] = False
        if batch == 2:
            mask[1, :, :, 3::11] = False
        for tensor_value in (key, value):
            view = tensor_value.reshape(batch * 8, 1, length, 128).expand(-1, 5, -1, -1)
            if view.stride(1) or view.untyped_storage().data_ptr() != tensor_value.untyped_storage().data_ptr():
                raise ValueError("The grouped view should preserve the native cache backing storage")

        def stock(q, k, v, m):
            return F.scaled_dot_product_attention(q, repeat_kv(k, 5), repeat_kv(v, 5), attn_mask=m,
                                                  is_causal=False).transpose(1, 2).contiguous()

        ordinary = partial(stock, query, key, value, mask)
        folded = partial(folded_masked_sdpa, query, key, value, mask, scale=None)
        ordinary()
        folded()
        a, left = inspect(ordinary, device)
        b, right = inspect(folded, device)
        if (not experiment.previous.signed.exact(a, b) or left["sdpa_operators"] != right["sdpa_operators"]
                or left["peak_allocated_increment_bytes"] <= right["peak_allocated_increment_bytes"]):
            raise ValueError("Expected exact stock SDPA backend and reduced allocation with folded views")
        cases[str(batch)] = {"length": length, "aliased_zero_stride_kv": True, "stock": left, "folded": right}
        print(batch, left["sdpa_operators"], left["cuda_launches"], right["cuda_launches"],
              left["peak_allocated_increment_bytes"], right["peak_allocated_increment_bytes"], flush=True)
    sources = (Path(__file__), Path("scripts/olmo32b_folded_masked_sdpa.py"))
    experiment.shared.save(out, {"all_exact": True, "device": str(device), "cases": cases,
                                 "source_sha256": {str(p): experiment.shared.sha256(p) for p in sources}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--output", type=Path, default=experiment.OUT / "dispatch.json")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (experiment.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"), args.output)
