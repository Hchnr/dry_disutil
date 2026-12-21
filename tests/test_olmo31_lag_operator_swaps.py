import torch

from scripts.export_olmo31_lag_operator_swaps import phase_gram, swap_gains, term_axes


def test_marginal_swaps_match_explicit_rotated_bilinear_operators():
    rng = torch.Generator().manual_seed(19)
    q = torch.randn(6, 7, dtype=torch.float64, generator=rng)
    k = torch.randn(6, 7, dtype=torch.float64, generator=rng)
    q_live = torch.tensor([False, True, True, False, False, True])
    k_live = torch.tensor([False, True, True, False, True, True])
    omega = torch.tensor([1., .61, .25], dtype=torch.float64)
    qi, ki = term_axes(3, q.device)
    q_rows, k_rows = q[qi], k[ki]
    gram = (q_rows @ q_rows.T) * (k_rows @ k_rows.T)
    missing = ~(q_live[qi] & k_live[ki])
    scores = swap_gains(gram.unsqueeze(0), phase_gram(omega, 1.23, (3, 11)), missing.unsqueeze(0))

    def error(keep_q, keep_k):
        out = q.new_tensor(0.)
        for lag in range(3, 12):
            for_query = torch.diag((lag * omega).cos())
            cross = torch.diag((lag * omega).sin())
            rotation = torch.cat((torch.cat((for_query, cross), dim=1),
                                  torch.cat((-cross, for_query), dim=1)), dim=0)
            full = q.T @ rotation @ k
            packed = (q * keep_q[:, None]).T @ rotation @ (k * keep_k[:, None])
            out += ((full - packed) * 1.23**2).square().sum()
        return out / 9

    new_q = q_live.clone()
    new_k = k_live.clone()
    for side in (new_q, new_k):
        side[[0, 3]] = True
        side[[2, 5]] = False
    torch.testing.assert_close(scores[0, 0, 2], error(q_live, k_live) - error(new_q, new_k))
