import math

import torch

from scripts import fit_olmo3_prefix_posterior_readout as fit
from scripts import olmo3_prefix_posterior_transfer as transfer


def test_posterior_token_mixture_is_gradient_free_sequence_mixture():
    prior = .7
    a = torch.log(torch.tensor([[.8, .2], [.1, .9], [.55, .45], [.5, .5]], dtype=torch.float64))
    t = torch.log(torch.tensor([[.2, .8], [.65, .35], [.75, .25], [.25, .75]], dtype=torch.float64))
    tokens = torch.tensor([0, 1, 1])
    la, lt = transfer.prefix_posterior(a, t, tokens, prior)
    distribution = transfer.mix(a, t, la[:, None], lt[:, None])
    j = torch.arange(len(tokens))
    observed = distribution[j, tokens].sum()
    expected = torch.logaddexp(a[j, tokens].sum() + math.log(prior),
                               t[j, tokens].sum() + math.log1p(-prior))
    torch.testing.assert_close(observed, expected, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(distribution.exp().sum(1), torch.ones(len(a), dtype=a.dtype))
    alternative = torch.tensor([1, 1, 1])
    alt_anchor, _ = transfer.prefix_posterior(a, t, alternative, prior)
    torch.testing.assert_close(alt_anchor[:1], la[:1], atol=0, rtol=0)
    assert alt_anchor[1] < la[1]


def test_residual_excludes_aliases_and_centers_on_selected_mass():
    before = torch.log(torch.tensor([[.6, .4, 0.], [.1, .9, 0.]], dtype=torch.float64))
    after = torch.log(torch.tensor([[.5, .5, 0.], [.3, .7, 0.]], dtype=torch.float64))
    supported = before.isfinite()
    delta = fit.residual(after, before, supported)
    assert delta[:, 2].eq(0).all()
    assert delta.isfinite().all()
    torch.testing.assert_close((before[0].exp() * delta[0]).sum(), torch.zeros((), dtype=before.dtype),
                               rtol=0, atol=1e-13)
    assert delta.abs().max() <= transfer.CLIP


def test_weighted_dual_ridge_matches_primal_and_preserves_unselected_rows():
    hidden = torch.tensor([[2., 0.], [1., 1.], [0., 2.]], dtype=torch.float64)
    weights = torch.tensor([.2, .3, .5], dtype=torch.float64)
    residual = torch.tensor([[.2, 0.], [.4, 0.], [.6, 0.]], dtype=torch.float64)
    support, update, ridge = fit.linear_fit(hidden, weights, {"posterior": residual, "static": -residual})
    w = weights / weights.mean()
    gram = hidden.T @ (w[:, None] * hidden)
    expected = torch.linalg.solve(gram + ridge * torch.eye(2, dtype=hidden.dtype),
                                  hidden.T @ (w[:, None] * residual[:, :1])).T
    assert support.tolist() == [True, False]
    torch.testing.assert_close(update["posterior"], expected, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(update["static"], -expected, rtol=1e-13, atol=1e-13)
