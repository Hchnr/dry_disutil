"""Compare native RoPE with both fused kernels on fixed sparse BF16 rows."""

import argparse
import fcntl
from pathlib import Path

import torch
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_run import save
from drydistill.olmo3_b2_prefill_rotary_restore import _rotary_restore
from drydistill.olmo3_b2_prefill_rotary_signed_zero import _signed_rotary_restore
from drydistill.olmo3_b2_rms_scalar_write import _variance_restore

SEED = 202612192017
SHAPE = (2, 1280, 4096)


def headed(x):
    return x.view(2, 1280, 32, 128).transpose(1, 2)


def compare(a, b):
    a, b = a.view(torch.int16), b.view(torch.int16)
    different = a != b
    zeros = ((a & 32767) == 0) & ((b & 32767) == 0)
    return {"elements": a.numel(), "different_bits": int(different.sum()),
            "signed_zero_only": int((different & zeros).sum()),
            "nonzero_difference": int((different & ~zeros).sum())}


@torch.inference_mode()
def probe(index):
    device = f"cuda:{index}"
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    pos = torch.arange(1280, device=device).float()[:, None]
    angles = (pos * torch.exp(-torch.arange(64, device=device).float() / 8)).repeat(1, 2)[None]
    cosine, sine = angles.cos().bfloat16(), angles.sin().bfloat16()
    results = {}
    for count in (0, 1733):
        width = max(1, count)
        thin = [torch.randn((2, 1280, width), dtype=torch.bfloat16, device=device) for _ in range(2)]
        mapping = [torch.full((4096,), -1, device=device, dtype=torch.int32) for _ in thin]
        for m in mapping:
            m[torch.randperm(4096, device=device)[:count]] = torch.arange(count, device=device, dtype=torch.int32)
        energy = [torch.zeros((2, 1280), dtype=torch.bfloat16, device=device) for _ in thin]
        means = [torch.full((2, 1280, 1), .095, device=device) for _ in thin]
        gain = [torch.randn((4096,), device=device) for _ in thin]
        native = [torch.empty(SHAPE, dtype=torch.bfloat16, device=device) for _ in thin]
        fused = [torch.empty_like(x) for x in native]
        _variance_restore[(2, 2560 * 8)](
            *thin, *mapping, *energy, *means, *gain, *native, width, width, 4095, 4095,
            4096, 512, 1e-5, 1e-5, enable_fp_fusion=False,
        )
        expected = apply_rotary_pos_emb(*map(headed, native), cosine, sine)
        arms = {}
        for role, kernel in (("initial", _rotary_restore), ("signed", _signed_rotary_restore)):
            kernel[(2, 2560 * 8)](
                *thin, *mapping, *energy, *means, *gain, *fused, cosine, sine, width, width, 4095, 4095,
                cosine.stride(0), sine.stride(0), cosine.stride(1), sine.stride(1), True,
                1e-5, 1e-5, 256, enable_fp_fusion=False,
            )
            arms[role] = [compare(a, headed(b)) for a, b in zip(expected, fused, strict=True)]
        results[count] = arms
    assert all(item["nonzero_difference"] == 0 for arms in results.values() for item in arms["initial"])
    assert all(item["different_bits"] == 0 for arms in results.values() for item in arms["signed"])
    return {"device": torch.cuda.get_device_name(device), "seed": SEED, "shape": list(SHAPE), "results": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, choices=(3, 5), default=3)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(args.output, probe(args.device))
