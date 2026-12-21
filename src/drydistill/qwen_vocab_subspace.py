"""Load a shared two-factor vocabulary tail with all original Qwen token IDs."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


class SubspaceInput(nn.Module):
    def __init__(self, weight, basis, coefficients, logical_rows):
        super().__init__()
        self.weight = weight
        self.basis = basis
        self.coefficients = coefficients
        self.register_buffer("logical_rows", logical_rows, persistent=False)

    def forward(self, input_ids):
        rows = self.logical_rows[input_ids.reshape(-1)]
        # Start with the full-width rows and write only the positions that use factors.
        boundary = self.weight.size(0)
        hidden = F.embedding(rows.clamp_max(boundary - 1), self.weight)
        positions = (rows >= boundary).nonzero().squeeze(1)
        coefficients = F.embedding(rows[positions] - boundary, self.coefficients)
        hidden.index_copy_(0, positions, F.linear(coefficients, self.basis.T))
        return hidden.view(*input_ids.shape, self.weight.size(1))


class SubspaceOutput(SubspaceInput):
    def forward(self, hidden):
        dense = F.linear(hidden, self.weight)
        reduced = F.linear(F.linear(hidden, self.basis), self.coefficients)
        return torch.cat((dense, reduced), dim=-1).index_select(-1, self.logical_rows)


def restore_subspace_vocabulary(model, checkpoint):
    """Attach the shared weights and factors after loading the normal Qwen body."""
    path = Path(checkpoint)
    info = json.loads((path / "mapping.json").read_text())
    weight = model.get_input_embeddings().weight
    factors = load_file(path / "vocabulary.safetensors", device=str(weight.device))
    basis, coefficients = (nn.Parameter(factors[name], requires_grad=weight.requires_grad)
                           for name in ("basis", "coefficients"))
    rows = torch.tensor(info["tail_to_prototype"], dtype=torch.long, device=weight.device)
    hidden_size = weight.size(1)
    full, split, rank = (info[key] for key in ("physical_size", "subspace_rows", "subspace_rank"))
    if (model.lm_head.weight is not weight or weight.size(0) != full
            or basis.shape != (rank, hidden_size) or coefficients.shape != (split, rank)
            or any(value.dtype != torch.bfloat16 for value in (weight, basis, coefficients))
            or rows.shape != (info["logical_size"],)
            or not rows.ge(0).all() or not rows.lt(full + split).all()):
        raise ValueError("Invalid tied Qwen vocabulary subspace")
    model.set_input_embeddings(SubspaceInput(weight, basis, coefficients, rows))
    model.set_output_embeddings(SubspaceOutput(weight, basis, coefficients, rows))
    model.config.vocab_size = info["logical_size"]
    model.model.vocab_size = info["logical_size"]
    model.vocab_size = info["logical_size"]
    return model
