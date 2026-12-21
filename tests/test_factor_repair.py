import torch

from drydistill.factor_repair import repaired_choices, transport_operators, window_errors


def test_matrix_free_adjoint_with_shared_receivers():
    gen = torch.Generator().manual_seed(44)
    design = torch.randn(7, 6, dtype=torch.float64, generator=gen)
    down = torch.randn(4, 3, dtype=torch.float64, generator=gen)
    receiver = torch.tensor([0, 0, 2, 1, 1, 2])
    x = torch.randn(6, dtype=torch.float64, generator=gen)
    probe = torch.randn(7, 4, dtype=torch.float64, generator=gen)
    a, at = transport_operators(design, down, receiver, 3)
    torch.testing.assert_close((a(x) * probe).sum(), x @ at(probe))


def test_shared_gate_and_down_can_recover_an_omitted_up_direction():
    gen = torch.Generator().manual_seed(82)
    calibrate = torch.randn(128, 3, generator=gen)
    unseen = torch.randn(64, 3, generator=gen)
    gate = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    up = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    down = torch.tensor([[1.0, -2.0], [2.0, -4.0]])
    choices, meta = repaired_choices(calibrate, gate, up, down, torch.tensor([0]), 1, 1e-7, 8)
    result = window_errors(unseen, (gate, up, down), choices)
    assert meta["atoms"] == 1
    assert result["up_only"]["sq"] < 1e-8
    assert result["down_only"]["sq"] > 1


def test_no_removed_channels_return_the_exact_checkpoint():
    x = torch.tensor([[1.0, 2.0], [1.0, -2.0]])
    gate, up, down = [torch.eye(2)] * 3
    choices, meta = repaired_choices(x, gate, up, down, torch.arange(2), 1, 0.1, 8)
    assert not meta
    result = window_errors(x, (gate, up, down), choices)
    assert all(record["sq"] == 0 for record in result.values())
