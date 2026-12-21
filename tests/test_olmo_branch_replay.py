from contextlib import ExitStack
from types import SimpleNamespace

import torch
from torch import nn

from drydistill.olmo_branch_replay import BranchBuffers, BranchSplice


def test_shared_history_patch_is_ignored_after_a_different_token():
    value = torch.tensor([1., 2.])
    a = BranchSplice((7, 8), patches={1: (0, value)})
    b = BranchSplice((7, 8), patches={1: (0, value)})
    a.choice(7, None)
    b.choice(9, None)
    assert a.choose_patch()[0] == 0
    assert a.matched_at == [1]
    assert b.choose_patch() is None


def test_patch_buffers_replace_only_the_matching_active_decode_row():
    model = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    norm = nn.Identity()
    model.config = SimpleNamespace(hidden_size=2)
    model.model = SimpleNamespace(layers=[SimpleNamespace(post_feedforward_layernorm=norm)])
    buffers = BranchBuffers(model, (0,), 2)
    original = torch.tensor([[[3., 4.]], [[5., 6.]]], dtype=torch.bfloat16)
    prefix = original.expand(-1, 2, -1)
    a = BranchSplice((7,), patches={1: (0, torch.tensor([1., 2.]))}, emitted=[7])
    b = BranchSplice((7,), patches={1: (0, torch.tensor([8., 9.]))}, emitted=[7])
    with ExitStack() as hooks:
        buffers.bind(model, hooks)
        assert torch.equal(norm(original).view(torch.int16), original.view(torch.int16))
        buffers.update([a, b], [4, 0])
        assert torch.equal(norm(original), torch.tensor([[[1., 2.]], [[5., 6.]]], dtype=original.dtype))
        assert torch.equal(norm(prefix), prefix)
        buffers.update([a, b], [0, 0])
        assert torch.equal(norm(original), original)
