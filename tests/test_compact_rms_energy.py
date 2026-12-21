import pytest
import torch
from torch.nn import functional as F

from drydistill.compact_rms_energy import DistributedRmsProjection
from drydistill.query_compact import CompactProjection


def projection(diagonal=False):
    layer = CompactProjection(2, 8, [1, 5], 2, dtype=torch.bfloat16, diagonal=diagonal)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1., 0.], [0., 2.], [1., 0.], [0., 1.]]))
    return layer


def test_distribute_existing_bf16_compensation_energy():
    stock = projection()
    gain = torch.tensor([0., 1., 0., 0., 0., 1., 0., 0.], dtype=torch.bfloat16)
    distributed = DistributedRmsProjection(stock, gain)
    activations = torch.tensor([[[1., 1.], [2., 3.]]], dtype=torch.bfloat16)

    expected = F.linear(activations, stock.weight).float().square().sum(-1)
    native = stock(activations)
    result = distributed(activations)

    assert result.shape == native.shape
    assert distributed.weight is stock.weight
    assert torch.equal(result.index_select(-1, stock.keep), native.index_select(-1, stock.keep))
    assert torch.equal(result.float().square().sum(-1), expected)
    assert not torch.equal(native.float().square().sum(-1), expected)


def test_distributed_rms_requires_zero_gains_and_pure_pca():
    stock = projection()
    with pytest.raises(ValueError, match="zero-gain"):
        DistributedRmsProjection(stock, torch.ones(8))
    with pytest.raises(ValueError, match="pure nonzero PCA"):
        DistributedRmsProjection(projection(diagonal=True), torch.zeros(8))
