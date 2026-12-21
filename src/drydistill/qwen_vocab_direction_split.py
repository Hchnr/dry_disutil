"""Vocabulary factors with separately active input, common, and output directions."""

import json
from pathlib import Path

import torch
from torch.nn.functional import embedding,linear

from .qwen_vocab_subspace import SubspaceInput,SubspaceOutput,restore_subspace_vocabulary


class SplitDirectionInput(SubspaceInput):
    def __init__(self, vocab, input_width):
        super().__init__(vocab.weight,vocab.basis,vocab.coefficients,vocab.logical_rows)
        self.input_width=input_width

    def forward(self, input_ids):
        ids=self.logical_rows[input_ids.reshape(-1)]
        boundary=self.weight.size(0)
        dense=embedding(ids.clamp_max(boundary-1),self.weight)
        at=(ids>=boundary).nonzero().squeeze(1)
        factor=embedding(ids[at]-boundary,self.coefficients[:,:self.input_width])
        replaced=linear(factor,self.basis[:self.input_width].T)
        dense.index_copy_(0,at,replaced)
        return dense.view(*input_ids.shape,self.weight.size(1))


class SplitDirectionOutput(SubspaceOutput):
    def __init__(self, vocab, output_start):
        super().__init__(vocab.weight,vocab.basis,vocab.coefficients,vocab.logical_rows)
        self.output_start=output_start

    def forward(self, hidden):
        exact=linear(hidden,self.weight)
        features=linear(hidden,self.basis[self.output_start:])
        tail=linear(features,self.coefficients[:,self.output_start:])
        return torch.cat((exact,tail),dim=-1).index_select(-1,self.logical_rows)


def restore_direction_split(model,path):
    path=Path(path)
    layout=json.loads((path/"mapping.json").read_text())["direction_split"]
    model=restore_subspace_vocabulary(model,path)
    native_input,native_output=model.get_input_embeddings(),model.lm_head
    rank=native_input.basis.size(0)
    input_rank=layout["input"]+layout["shared"]
    if rank!=sum(layout.values()) or min(layout.values())<1:
        raise ValueError("Invalid physically shared vocabulary direction counts")
    model.set_input_embeddings(SplitDirectionInput(native_input,input_rank))
    model.set_output_embeddings(SplitDirectionOutput(native_output,layout["input"]))
    return model
