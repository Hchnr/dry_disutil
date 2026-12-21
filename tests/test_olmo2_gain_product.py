from pathlib import Path
from runpy import run_path

import torch


def test_product_mask_completes_only_eligible_planes_and_keeps_existing_erasures(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    extend = run_path(str(scripts / "olmo2_gain_product.py"))["extend_mask"]
    gains = torch.tensor([[[[[-0.001, 0.0, 0.001], [0.0, -0.002, 0.0]]],
                           [[[0.0005, 0.001, 0.0], [-0.0004, 0.001, -0.001]]]]], dtype=torch.float64)
    baseline = gains.abs() < 1.e-6
    actual, products = extend(gains, baseline, 1.e-6)
    torch.testing.assert_close(products, torch.tensor([[[5.e-7, 2.e-6, 1.e-6]]], dtype=torch.float64))
    assert actual[..., 0].all() and actual[..., 2].all()
    assert torch.equal(actual[..., 1], baseline[..., 1])
    assert (actual | baseline).equal(actual)
