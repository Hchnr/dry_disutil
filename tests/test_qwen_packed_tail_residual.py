import torch
from torch import nn

from drydistill.qwen_packed_tail_residual import PackedTailOutput, carriers, cleared, pack, unpack


def test_packed_payload_preserves_cleared_coefficients_and_unselected_bits():
    basis = torch.diag(torch.linspace(0.5, 2.0, 128)).bfloat16()
    original = torch.linspace(-2.0, 2.0, 256).reshape(2, 128).bfloat16()
    indices = torch.tensor([[0, 255, 14, 128], [255, 0, 31, 127]])
    amplitudes = torch.tensor([[-128, 127, 0, -1], [127, -128, -3, 69]])
    canonical = cleared(original, basis)
    packed = pack(canonical, basis, indices, amplitudes)
    decoded, recovered_indices, recovered_amplitudes = unpack(packed, basis)
    mask = torch.ones(128, dtype=torch.bool)
    mask[carriers(basis)] = False

    assert packed.shape == original.shape and packed.dtype == original.dtype
    assert torch.equal(packed[:, mask].view(torch.int16), original[:, mask].view(torch.int16))
    assert torch.equal(decoded.view(torch.int16), canonical.view(torch.int16))
    assert torch.equal(recovered_indices, indices)
    assert torch.equal(recovered_amplitudes, amplitudes)


def test_packed_readout_only_corrects_tail_rows_and_uses_nonpersistent_buffers():
    identity = torch.eye(2, dtype=torch.bfloat16)
    directions = torch.tensor([[1, 0], [0, 1], [1, 1], [-1, 0]], dtype=torch.bfloat16)
    layer = PackedTailOutput(
        nn.Parameter(identity.clone()),
        nn.Parameter(identity.clone()),
        nn.Parameter(identity.clone()),
        torch.tensor([3, 0, 2, 1]),
        directions,
        torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]]),
        torch.tensor([[1.0, 2.0, 0.0, 1.0], [0.0, 1.0, 0.0, -1.0]]),
    )

    actual = layer(torch.tensor([[2, 1]], dtype=torch.bfloat16))
    assert torch.equal(actual, torch.tensor([[2, 2, 4, 1]], dtype=torch.bfloat16))
    assert set(layer.state_dict()) == {"weight", "basis", "coefficients"}
