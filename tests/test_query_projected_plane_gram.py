import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from query_body_fisher import output_geometry
from query_gain_residual_fit import fit_scales
from query_projected_plane_gram import projected_gram, scaled_document
from query_projected_plane_guard import guarded_swaps
from query_projection_residual_fit import query_targets, score_jacobian
from transformers.models.olmo3.modeling_olmo3 import rotate_half


def test_projected_gram_matches_materialized_rms_jacobian_with_query_offset():
    gen = torch.Generator().manual_seed(25)
    output = torch.randn(4, 6, generator=gen)
    weight = torch.randn(6, 6, generator=gen)
    norm = SimpleNamespace(weight=torch.rand(6, generator=gen), variance_epsilon=1e-5)
    response = torch.randn(2, 2, 4, 3, generator=gen)
    geometry = output_geometry(output, SimpleNamespace(weight=weight), norm, heads=2)

    delta = torch.einsum('hbpd,ohd->hbpo', response, weight.reshape(6, 2, 3))
    values = output[1:3]
    energy = values.square().sum(-1) + 6 * norm.variance_epsilon
    projection = (delta * values[None, :, None]).sum(-1) / energy[None, :, None]
    jacobian = (delta - projection[..., None] * values[None, :, None]) * norm.weight
    jacobian *= (6 / energy).sqrt()[None, :, None, None]
    expected = (jacobian @ jacobian.mT).sum(1)
    torch.testing.assert_close(projected_gram(response, geometry, 1), expected)


def test_scale_respects_prior_on_absent_coordinates_and_preserves_correlation():
    gram = torch.tensor([[2.0, -1.0, 0.0], [-1.0, 8.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    prior = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
    result = scaled_document(gram, prior, prior > 0, 0.25, 4.0)
    torch.testing.assert_close(result.diagonal(), torch.tensor([1.4, 5.6, 4.0], dtype=gram.dtype))
    correlation = result[0, 1] / (result[0, 0] * result[1, 1]).sqrt()
    torch.testing.assert_close(correlation, torch.tensor(-0.25, dtype=gram.dtype))
    assert bool((torch.linalg.eigvalsh(result) > 0).all())


def test_guard_honors_individual_projection_rows_and_document_agreement():
    anchor = torch.tensor([[[True, False, False, False]]])
    # Plane 2 has better objective values but would redistribute rows between Q and K.
    rows = torch.tensor([[[[2, 2, 1, 2]], [[1, 1, 2, 1]]]])
    eligible = torch.ones_like(anchor)
    prior = torch.ones_like(anchor, dtype=torch.float64)
    diagonal = torch.tensor([[4.0, 4.01, 3.9, 3.8], [3.0, 2.0, 0.1, 0.1], [3.0, 1.0, 0.1, 4.0]],
                            dtype=torch.float64)
    matrices = torch.diag_embed(diagonal)[:, None, None]
    limits = {'max_priority_ratio': 4.0, 'max_head_prior_increase': 0.08, 'max_global_prior_increase': 0.005,
              'max_swaps': 1}

    candidate, swaps, fraction = guarded_swaps(anchor, matrices, rows, eligible, prior, limits)
    assert swaps[0]['trimmed_plane'] == 1
    assert torch.equal(candidate, torch.tensor([[[False, True, False, False]]]))
    torch.testing.assert_close(torch.tensor(fraction), torch.tensor(0.0025))


def test_gain_ridge_does_not_revive_inactive_plane_and_caps_signed_change():
    gram = torch.tensor([[[4.0, 0.0, 0.0, 4.0], [0.0, 2.0, 0.0, -0.06],
                          [0.0, 0.0, 0.0, 0.0], [4.0, -0.06, 0.0, 5.0]]], dtype=torch.float64)
    expected = torch.tensor([[1.125, 1.0 - 0.06 / 2.15, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(fit_scales(gram, ridge=0.05, radius=0.125), expected)


def test_score_jacobian_includes_both_rotation_and_global_rms_derivative():
    gen = torch.Generator().manual_seed(113)
    raw = torch.randn(2, 3, 4, generator=gen, dtype=torch.float64)
    keys = torch.randn(2, 5, 4, generator=gen, dtype=torch.float64)
    phase = torch.randn(3, 2, generator=gen, dtype=torch.float64)
    angles = torch.cat((phase, phase), dim=-1)
    cos, sin = angles.cos(), angles.sin()
    gains = torch.rand(2, 1, 4, generator=gen, dtype=torch.float64)
    scaling = 0.5

    def evaluate(projection):
        denom = (projection.square().sum((0, 2)) + 8e-3).div(8).sqrt()[None, :, None]
        query = projection * gains / denom
        return ((query * cos + rotate_half(query) * sin) @ keys.mT) * scaling

    energy = raw.square().sum((0, 2)) + 8e-3
    jac = score_jacobian(keys, cos, sin, gains, raw, evaluate(raw), energy, scaling)
    offset = torch.zeros_like(raw)
    offset[1, 2, 3] = 1e-5
    finite = (evaluate(raw + offset) - evaluate(raw - offset)) / 2e-5
    torch.testing.assert_close(jac[1, 2, :, 3], finite[1, 2], rtol=1e-7, atol=1e-8)


def test_query_repair_cannot_use_the_sketch_energy_slot():
    gen = torch.Generator().manual_seed(15)
    keys = torch.randn(1, 7, 4, generator=gen, dtype=torch.float64)
    raw = torch.randn(1, 2, 4, generator=gen, dtype=torch.float64)
    gains = torch.tensor([[[0.4, 0.0, 0.5, 0.0]]], dtype=torch.float64)
    cos = torch.ones((2, 4), dtype=torch.float64)
    sin = torch.zeros_like(cos)
    energy = raw.square().sum((0, 2)) + 1e-4
    normalized = raw * gains * (4 / energy).sqrt()[None, :, None]
    score = normalized @ keys.mT * 0.5
    target = score + 0.1 * keys[:, None, :, 0]
    active = torch.tensor([[True, False, True, False]])
    result = query_targets(keys, cos, sin, gains, raw, score, energy, target, score.softmax(-1), 0.5, 0.1, active)
    assert torch.equal(result[:, ~active[0]], torch.zeros((2, 2), dtype=result.dtype))
    assert bool((result[:, active[0]].abs().sum(-1) > 0).all())
