from pathlib import Path

import torch


def test_shared_k_axis_selection_matches_exhaustive_group_search(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from olmo2_bounded_axes import plane_bound
    from olmo32b_gqa_bounded_axes import mask_choices, most_shared_axes, pair

    q_gain = torch.tensor(
        [[[[[0.07, 0.6], [0.03, 0.52], [0.05, 0.02], [0.1, 0.67], [0.79, 0.03]]]]], dtype=torch.double
    )
    k_gain = torch.tensor([[[[0.25, 0.17]]]], dtype=torch.double)
    q_base = q_gain < 0.05
    k_base = k_gain < 0.05
    cap = 0.016
    q, k, bound = most_shared_axes(q_gain, k_gain, q_base, k_base, cap)
    assert (q | q_base).equal(q)
    assert (k | k_base).equal(k)
    assert float(bound.max()) <= cap

    codes = torch.cartesian_prod(*(torch.arange(4) for _ in range(6)))
    options = mask_choices()[codes]
    q0, k0 = q_base.flatten(0, 2), k_base.flatten(0, 2)
    extra_q, extra_k = q0 | options[:, :5], k0 | options[:, 5]
    before = pair(q0, k0)
    before_gains = pair(q_gain.flatten(0, 2), k_gain.flatten(0, 2))
    admissible = (plane_bound(before_gains, before, pair(extra_q, extra_k)) <= cap).all(-1)
    rows = (extra_q & ~q0).sum((-1, -2)) + (extra_k & ~k0).sum(-1)
    selected = (q & ~q_base).sum() + (k & ~k_base).sum()
    assert selected == rows[admissible].max()
