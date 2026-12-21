from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture()
def swap_module(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "query_output_kl_swaps.py"))


def test_query_gate_matches_two_sided_binary_mask_and_can_restore(swap_module):
    block = SimpleNamespace(self_attn=SimpleNamespace(q_norm=torch.nn.Identity(), k_norm=torch.nn.Identity()))
    model = SimpleNamespace(device="cpu", model=SimpleNamespace(layers=[block]))
    base = torch.zeros(1, 2, 1, 2, 2, dtype=torch.bool)
    base[0, 1, 0, 0, 0] = True
    query = torch.tensor([[2., 3., 5., 7.]])
    key = torch.tensor([[11., 13., 17., 19.]])
    gates = torch.tensor([[[0., 1.]]], requires_grad=True)
    with swap_module["projection_gates"](model, base, gates):
        scores = block.self_attn.q_norm(query) @ block.self_attn.k_norm(key).mT
    with swap_module["projection_gates"](model, base, gates.detach(), mask_keys=True):
        reference = block.self_attn.q_norm(query) @ block.self_attn.k_norm(key).mT
    torch.testing.assert_close(scores, reference)
    gradient = torch.autograd.grad(scores.sum(), gates)[0]
    torch.testing.assert_close(gradient, torch.tensor([[[85., 172.]]]))


def test_exchanges_preserve_exact_rows_and_head_floor(swap_module):
    base = torch.zeros(1, 2, 2, 2, 12, dtype=torch.bool)
    anchor = torch.zeros(1, 2, 12, dtype=torch.bool)
    anchor[0, 0, :4] = True
    anchor[0, 1, :3] = True
    penalty = torch.zeros_like(anchor, dtype=torch.float32)
    penalty[0, 1, 0], penalty[0, 0, 0] = -9, -4
    penalty[0, 0, 4], penalty[0, 1, 3] = 8, 7
    alternatives, changes = swap_module["exchanges"](anchor, base, torch.ones_like(penalty), penalty, (1,))
    edited = alternatives[1]
    assert changes == [(0, 15, 11.)]
    assert int((~edited).sum()) == int((~anchor).sum())
    assert int((~edited).sum(-1).min()) == 8


def test_priority_bound_prevents_distant_plane_exchanges(swap_module):
    base = torch.zeros(1, 2, 1, 2, 12, dtype=torch.bool)
    anchor = torch.zeros(1, 1, 12, dtype=torch.bool)
    anchor[..., :2] = True
    priority = torch.tensor([[[1.3, 1.4, 1.8, 1.9, 4.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0]]])
    gradient = torch.tensor([[[-3.0, -2.0, 1.0, 0.5, 99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
    options, moves = swap_module["exchanges"](anchor, base, priority, gradient, (1,), bound_priority=True)
    assert moves == [(0, 2, 4.0)]
    assert options[1].flatten()[2] and not options[1].flatten()[4]
