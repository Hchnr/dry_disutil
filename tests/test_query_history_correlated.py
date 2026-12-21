from pathlib import Path
from runpy import run_path

import torch


def test_body_fisher_cross_terms_match_the_rotary_mask_kl_hessian(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    gram = run_path(str(scripts / "query_history_correlated.py"))["body_gram"]
    rng = torch.Generator().manual_seed(8)
    q, k, rq, rk = (torch.randn(1, 6, 4, dtype=torch.float64, generator=rng) for _ in range(4))
    result = gram(q, k, rq, rk, 0.5, window=4, first_query=2)[0]
    positions = torch.arange(6)
    queries = positions[2:]
    visible = (positions[None, :] <= queries[:, None]) & (positions[None, :] > queries[:, None] - 4)
    body = visible & (positions[None, :] < queries[:, None]) & (positions[None, :] > 0)
    logits = (q[0, queries] @ k[0].mT * 0.5).masked_fill(~visible, -torch.inf)
    probability = logits.softmax(-1)
    pair_scores = (rq[0, queries, None, :] * rk[0, None, :, :]).reshape(4, 6, 2, 2).sum(2)
    pair_scores *= 0.5 * body[..., None]

    def mean_kl(mask):
        contribution = pair_scores @ mask
        return ((logits - contribution).logsumexp(-1) - logits.logsumexp(-1)
                + (probability * contribution).sum(-1)).mean()

    expected = torch.autograd.functional.hessian(mean_kl, torch.zeros(2, dtype=torch.float64))
    torch.testing.assert_close(result, expected)
    assert abs(float(result[0, 1])) > 1e-4
