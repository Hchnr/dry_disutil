import torch

from drydistill.rope_repair import PhaseMoments, coefficient_gram, fit_rotation


def test_phase_grams_match_explicit_causal_logits():
    rng = torch.Generator().manual_seed(44)
    query = torch.randn(2, 6, 5, generator=rng, dtype=torch.double)
    key = torch.randn_like(query)
    gain = torch.randn(2, 6, generator=rng, dtype=torch.double)
    keep = torch.tensor([[1, 0, 1, 1, 0, 0], [1, 0, 1, 1, 0, 1]], dtype=torch.bool)
    rates = torch.tensor([0.8, 0.13, 0.02], dtype=torch.double)
    phases = PhaseMoments.causal(rates, length=7, window=3)
    hess, cross, target = coefficient_gram(key @ key.mT, keep, gain, keep, phases)
    qgram = query @ query.mT
    predicted = ((hess - cross - cross.mT + target) * qgram).sum(dim=(-1, -2))
    wanted = torch.zeros_like(predicted)
    for lag, count in enumerate((7, 6, 5)):
        angle = rates.repeat(2) * lag
        sign = torch.tensor([1., 1., 1., -1., -1., -1.])
        cos = angle.cos()[None, :, None]
        sin = (sign * angle.sin())[None, :, None]
        original = cos * key + sin * key[:, phases.partner]
        masked = key * keep[:, :, None]
        masked = cos * masked + sin * masked[:, phases.partner]
        original = (query * gain[:, :, None]).mT @ original
        masked = (query * (gain * keep)[:, :, None]).mT @ masked
        wanted += (original - masked).square().sum(dim=(-1, -2)) * count / 18
    torch.testing.assert_close(predicted, wanted)


def test_fitted_rotation_redistributes_weight_without_changing_rms_energy():
    query = torch.tensor([[[1., 0.], [0., 0.], [0., 1.], [1., 0.]]], dtype=torch.double)
    key = torch.eye(4, dtype=torch.double).unsqueeze(0)
    key[:, 3] = key[:, 0]
    keep = torch.tensor([[True, False, True, False]])
    gain = torch.ones_like(keep, dtype=torch.double)
    phase = PhaseMoments.causal(torch.zeros(2), length=32)
    hess, cross, target = coefficient_gram(key @ key.mT, keep, gain, keep, phase)
    rot, before, after, rate = fit_rotation(query @ query.mT, hess, cross, target, keep)
    assert rate.item() > 0
    assert after.item() < before.item()
    updated = rot @ query
    torch.testing.assert_close(updated.mT @ updated, query.mT @ query, atol=1e-14, rtol=1e-14)
