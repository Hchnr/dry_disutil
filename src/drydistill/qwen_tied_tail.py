"""Recover Qwen's original logical vocabulary from fewer physical tied rows."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class LogicalInput(nn.Module):
    def __init__(self, weight, logical_rows):
        super().__init__()
        self.weight = weight
        self.register_buffer("logical_rows", logical_rows, persistent=False)

    def forward(self, input_ids):
        physical = self.logical_rows.index_select(0, input_ids.reshape(-1)).view_as(input_ids)
        return F.embedding(physical, self.weight)


class LogicalOutput(nn.Module):
    def __init__(self, weight, logical_rows):
        super().__init__()
        self.weight = weight
        self.register_buffer("logical_rows", logical_rows, persistent=False)

    def forward(self, hidden):
        return F.linear(hidden, self.weight).index_select(-1, self.logical_rows)


def restore_logical_vocabulary(model, checkpoint):
    """Use the physical BF16 prototypes for all of the original logical token IDs."""
    plan = json.loads((Path(checkpoint) / "mapping.json").read_text())
    weight = model.get_input_embeddings().weight
    if model.lm_head.weight is not weight or weight.dtype != torch.bfloat16:
        raise ValueError("Expected the native physical BF16 vocabulary tie")
    prefix, physical, logical = (plan[key] for key in ("encoded_size", "physical_size", "logical_size"))
    tail = torch.tensor(plan["tail_to_prototype"], dtype=torch.long, device=weight.device)
    if (weight.shape[0] != physical or tail.size() != (logical - prefix,)
            or not tail.ge(0).all() or not tail.lt(physical - prefix).all()):
        raise ValueError("Invalid logical Qwen vocabulary mapping")
    logical_rows = torch.cat((torch.arange(prefix, device=weight.device), prefix + tail))
    model.set_input_embeddings(LogicalInput(weight, logical_rows))
    model.set_output_embeddings(LogicalOutput(weight, logical_rows))
    model.config.vocab_size = logical
    model.model.vocab_size = logical
    model.vocab_size = logical
    return model
