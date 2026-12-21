"""Decode OLMo tail embeddings from two exact rows and a shared residual basis."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn.functional import embedding, linear

from .olmo_vocab_parent import ParentResidualInput
from .olmo_vocab_tail import load_vocab_tail

SECOND_PARENT = "embedding_second_parent.safetensors"


class PairedParentResidualInput(ParentResidualInput):
    """Reuse the parent's validation and logical row layout for an additive second row."""

    def __init__(self, tail, parents, gain, second_parents, second_gain):
        super().__init__(tail, parents, gain)
        if (
            second_parents.shape != parents.shape
            or second_parents.dtype != torch.int32
            or second_gain.shape != gain.shape
            or second_gain.dtype != torch.bfloat16
            or second_parents.min().item() < 0
            or second_parents.max().item() >= self.weight.shape[0]
            or not torch.isfinite(second_gain).all()
            or second_gain.min().item() < 0
            or second_gain.max().item() > 1
            or ((second_parents == parents) & (second_gain != 0)).any().item()
        ):
            raise ValueError("Invalid second exact-parent map or gains")
        self.register_buffer("second_parents", second_parents, persistent=False)
        self.second_gain = nn.Parameter(second_gain, requires_grad=False)

    def forward(self, input_ids):
        rows = self.tail.logical_rows[input_ids.reshape(-1)]
        exact_count = self.weight.shape[0]
        values = embedding(rows.clamp_max(exact_count - 1), self.weight)
        positions = (rows >= exact_count).nonzero().flatten()
        destination = rows[positions] - exact_count
        residual = linear(self.tail.coefficients[destination], self.tail.basis.T).float()
        first = self.gain[destination, None].float() * embedding(self.parents[destination], self.weight).float()
        second = self.second_gain[destination, None].float() * embedding(
            self.second_parents[destination], self.weight
        ).float()
        values.index_copy_(0, positions, (residual + first + second).to(values.dtype))
        return values.reshape(*input_ids.shape, self.weight.shape[-1])


def load_paired_parent_vocab(path, device):
    path = Path(path)
    plan = json.loads((path / "mapping.json").read_text())
    model = load_vocab_tail(path, device)
    first = load_file(path / "embedding_parent.safetensors", device=str(device))
    second = load_file(path / SECOND_PARENT, device=str(device))
    if set(first) != {"gain", "parents"} or set(second) != set(first) or plan["factor_side"] != "input":
        raise ValueError("Unexpected paired parent checkpoint format")
    model.set_input_embeddings(
        PairedParentResidualInput(
            model.get_input_embeddings(), first["parents"], first["gain"], second["parents"], second["gain"]
        )
    )
    if sum(p.numel() for p in model.parameters()) != plan["effective_parameters"]:
        raise ValueError("Unexpected paired parent physical parameter count")
    return model.eval()
