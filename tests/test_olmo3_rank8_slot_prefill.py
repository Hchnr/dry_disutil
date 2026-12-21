import pytest
import torch

from drydistill.olmo3_rank8_slot_prefill import _square_rank8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
@pytest.mark.parametrize("rows", (16, 33, 281, 319, 643, 1217, 1280, 1603))
@torch.inference_mode()
def test_rank8_square_preparation_matches_native_fp32_bits(rows):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(104953)

    def sample(shape):
        mantissa = torch.randn(shape, generator=gen, device=device)
        exponent = torch.randint(-9, 10, shape, generator=gen, device=device)
        return (mantissa * torch.exp2(exponent)).to(torch.bfloat16)

    width, q_stride, k_stride = 4096, 806, 927
    hidden = sample((rows, width))
    query, key = sample((rows, q_stride)), sample((rows, k_stride))
    square = torch.empty_like(hidden, dtype=torch.float32)
    a, b = (torch.empty(rows, device=device) for _ in range(2))
    _square_rank8[(rows, 8)](
        hidden, query, key, q_stride, k_stride, q_stride - 8, k_stride - 8, square, a, b, width, 512,
        enable_fp_fusion=False,
    )
    assert square.view(torch.int32).equal(hidden.float().square().view(torch.int32))
    assert a.view(torch.int32).equal(query[:, -8:].float().square().sum(-1).view(torch.int32))
    assert b.view(torch.int32).equal(key[:, -8:].float().square().sum(-1).view(torch.int32))
