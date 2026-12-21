"""Load Qwen subspace vocabularies with a small exact, output-only tail."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn.functional import linear

from .qwen_vocab_subspace import SubspaceOutput, restore_subspace_vocabulary


class ExactOutputTail(SubspaceOutput):
    def __init__(self, shared, exact_output, low_rows):
        boundary = shared.weight.size(0) + shared.coefficients.size(0)
        locations = torch.arange(boundary, device=shared.weight.device)
        locations[low_rows + shared.weight.size(0)] = torch.arange(
            boundary, boundary + len(low_rows), device=locations.device,
        )
        super().__init__(shared.weight, shared.basis, shared.coefficients, locations[shared.logical_rows])
        self.exact_output = nn.Parameter(exact_output, requires_grad=False)

    def forward(self, hidden):
        dense = linear(hidden, self.weight)
        low_rank = linear(linear(hidden, self.basis), self.coefficients)
        restored = linear(hidden, self.exact_output)
        return torch.cat((dense, low_rank, restored), -1).index_select(-1, self.logical_rows)


def restore_asymmetric_vocabulary(model, path):
    path = Path(path)
    info = json.loads((path / "mapping.json").read_text())
    model = restore_subspace_vocabulary(model, path)
    old = model.lm_head
    rows = torch.tensor(info["output_exact_low_rank_indices"], device=old.weight.device, dtype=torch.long)
    extra = load_file(path / "asymmetric_output.safetensors", device=str(rows.device))["exact_output"]
    if (rows.ndim != 1 or not len(rows) or not rows.equal(rows.unique(sorted=True))
            or not rows.ge(0).all() or not rows.lt(old.coefficients.size(0)).all()
            or extra.dtype != torch.bfloat16 or extra.shape != (len(rows), old.weight.size(1))):
        raise ValueError("Invalid Qwen output-only exact row layout")
    model.set_output_embeddings(ExactOutputTail(old, extra, rows))
    return model
