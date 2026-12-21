"""Use an existing exact embedding plus a compact learned residual for tail rows."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn.functional import embedding, linear

from .olmo_vocab_tail import load_vocab_tail


class ParentResidualInput(nn.Module):
    """Evaluate the native logical IDs without replacing any token ID."""

    def __init__(self, tail, parents, gain):
        super().__init__()
        self.tail = tail
        total = tail.coefficients.shape[0]
        if (
            parents.shape != (total,)
            or parents.dtype != torch.int32
            or gain.shape != (total,)
            or gain.dtype != torch.bfloat16
            or parents.min().item() < 0
            or parents.max().item() >= tail.weight.shape[0]
            or not torch.isfinite(gain).all()
            or gain.min().item() < 0
            or gain.max().item() > 1
        ):
            raise ValueError("Invalid exact-parent map or gains")
        self.register_buffer("parents", parents, persistent=False)
        self.gain = nn.Parameter(gain, requires_grad=False)

    @property
    def weight(self):
        return self.tail.weight

    def forward(self, input_ids):
        rows = self.tail.logical_rows[input_ids.reshape(-1)]
        exact_count = self.weight.shape[0]
        values = embedding(rows.clamp_max(exact_count - 1), self.weight)
        positions = (rows >= exact_count).nonzero().flatten()
        destination = rows[positions] - exact_count
        residual = linear(self.tail.coefficients[destination], self.tail.basis.T)
        anchors = embedding(self.parents[destination], self.weight)
        reconstructed = (residual.float() + self.gain[destination, None].float() * anchors.float()).to(
            values.dtype
        )
        values.index_copy_(0, positions, reconstructed)
        return values.reshape(*input_ids.shape, self.weight.shape[-1])


def load_parent_vocab(path, device):
    path = Path(path)
    proof = json.loads((path / "mapping.json").read_text())
    model = load_vocab_tail(path, device)
    parts = load_file(path / "embedding_parent.safetensors", device=str(device))
    if set(parts) != {"gain", "parents"} or proof["factor_side"] != "input":
        raise ValueError("Unexpected predictive input format")
    model.set_input_embeddings(
        ParentResidualInput(model.get_input_embeddings(), parts["parents"], parts["gain"])
    )
    if sum(p.numel() for p in model.parameters()) != proof["effective_parameters"]:
        raise ValueError("The exact-parent checkpoint physical count changed")
    return model.eval()
