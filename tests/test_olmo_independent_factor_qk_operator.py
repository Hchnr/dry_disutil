import torch

from scripts import audit_olmo31_independent_factor_qk_operator as audit


def test_high_band_gram_matches_explicit_frobenius_operator():
    generator = torch.Generator().manual_seed(54)
    shape = (2, 6, 8)
    target = [torch.randn(shape, generator=generator, dtype=torch.float64) for _ in range(2)]
    approx = [torch.randn(shape, generator=generator, dtype=torch.float64) for _ in range(2)]
    freq = torch.tensor([1., .31, .12], dtype=torch.float64)
    amplitude, scale = 1.2, 17.5
    offsets = (3, 7)
    axes = audit.phase.term_axes(len(freq), freq.device)
    phases = audit.phase.phase_gram(freq, amplitude, offsets)
    actual = audit.mode_stats(target, approx, axes, phases, scale)

    explicit = []
    for lag in range(offsets[0], offsets[1] + 1):
        c, s = (lag * freq).cos().diag(), (lag * freq).sin().diag()
        rot = torch.cat((torch.cat((c, s), dim=1), torch.cat((-s, c), dim=1)), dim=0) * amplitude**2
        p, q = [pair[0].mT @ rot @ pair[1] for pair in (target, approx)]
        explicit.append(torch.stack((p.square().sum(), (p - q).square().sum(),
                                     q.square().sum(), (p * q).sum())))
    ideal = torch.stack(explicit).mean(0) / scale
    torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64), ideal, rtol=1e-14, atol=1e-14)
