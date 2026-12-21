"""Summarize exactly where the written BF16 change lands in the anchor tensor."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from scripts import run_olmo31_math_margin_dense_suffix as dense
from scripts.ifeval_run import sha, verify, write_json

OUT = dense.REPORT / "physical_displacement.json"


def audit():
    plan = dense.freeze()
    checkpoint_file = dense.REPORT / "checkpoints.json"
    checkpoint = dense.read(checkpoint_file)
    verify(dense.REPORT / "fit_protocol.json", checkpoint["protocol_sha256"])
    verify(dense.REPORT / "fit.json", checkpoint["fit_sha256"])
    anchor = plan["models"]["fusion"]
    sources = {"fusion": anchor, **checkpoint["models"]}
    tensor_name = checkpoint["changed_tensor"]
    torch.set_num_threads(4)
    with ExitStack() as stack:
        tensors = {}
        for role, metadata in sources.items():
            shards = metadata["shards"]
            if len(shards) != 1:
                raise ValueError("Expected one native safetensors file")
            file = Path(metadata["path"]) / next(iter(shards))
            tensors[role] = stack.enter_context(safe_open(file, framework="pt", device="cpu")).get_tensor(tensor_name)
        weight = tensors.pop("fusion")
        if weight.dtype != torch.bfloat16 or any(x.shape != weight.shape or x.dtype != weight.dtype
                                                for x in tensors.values()):
            raise ValueError("Invalid native BF16 shapes")

        magnitude = weight.view(torch.int16).bitwise_and(0x7fff)
        histogram = torch.bincount(magnitude.flatten().to(torch.int32), minlength=32768).numpy()
        cut = np.searchsorted(histogram.cumsum(), weight.numel() * np.array([.25, .5, .75]))
        cut_value = torch.tensor(cut, dtype=torch.int16).view(torch.bfloat16).float().tolist()
        sq = {role: np.zeros(4) for role in ("fusion", *tensors)}
        changed = {role: np.zeros(4, dtype=np.int64) for role in tensors}
        count = np.zeros(4, dtype=np.int64)
        boundaries = torch.from_numpy(cut).to(torch.int16)
        for index in range(0, len(weight), 64):
            block = slice(index, index + 64)
            reference = weight[block].float().flatten()
            bins = torch.bucketize(magnitude[block].flatten(), boundaries).numpy()
            count += np.bincount(bins, minlength=4)
            sq["fusion"] += np.bincount(bins, weights=reference.square().numpy(), minlength=4)
            for role, tensor in tensors.items():
                delta = tensor[block].float().flatten() - reference
                sq[role] += np.bincount(bins, weights=delta.square().numpy(), minlength=4)
                changed[role] += np.bincount(bins[delta.numpy() != 0], minlength=4)

    fit = dense.read(dense.REPORT / "fit.json")
    for role in tensors:
        expected = fit["bf16"]["bf16_square_doses"][role]
        if not np.isclose(sq[role].sum(), expected, rtol=1e-7, atol=0):
            raise ValueError(f"Physical {role} dose differs from the fitting receipt")
    result = {
        "checkpoints_sha256": sha(checkpoint_file),
        "tensor": tensor_name, "shape": tuple(weight.shape),
        "anchor_absolute_cutoffs": cut_value,
        "bin_counts": count.tolist(),
        "physical": {
            role: {
                "changed_counts": changed[role].tolist(),
                "change_fraction_by_bin": (changed[role] / count).tolist(),
                "squared_dose_fraction_by_bin": (sq[role] / sq[role].sum()).tolist(),
                "relative_frobenius": np.sqrt(sq[role].sum() / sq["fusion"].sum()),
            }
            for role in tensors
        },
    }
    write_json(OUT, result)
    print(result, flush=True)


if __name__ == "__main__":
    audit()
