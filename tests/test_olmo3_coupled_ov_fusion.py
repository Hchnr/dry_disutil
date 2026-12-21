import torch

from scripts.audit_olmo3_coupled_ov_head_guard import guard, squared_distance
from scripts.olmo3_coupled_ov_fusion import (
    aligned,
    merge_group_outputs,
    operator_residual,
    pack,
    rank_product,
    refine_gauge,
    unpack,
)


def test_rank_projection_matches_dense_svd_and_tail_energy():
    rng = torch.Generator().manual_seed(191)
    left = torch.randn(2, 23, 8, generator=rng, dtype=torch.float64)
    right = torch.randn(2, 8, 17, generator=rng, dtype=torch.float64)
    output, value, floor, energy = rank_product(left, right, 4)
    target = left @ right
    u, s, vh = torch.linalg.svd(target, full_matrices=False)
    expected = (u[..., :4] * s[..., None, :4]) @ vh[..., :4, :]
    torch.testing.assert_close(output @ value, expected)
    torch.testing.assert_close(floor, s[..., 4:].square().sum(dim=-1))
    torch.testing.assert_close(energy, target.square().sum(dim=(-1, -2)))
    torch.testing.assert_close(operator_residual(left, right, output, value), floor)


def test_balanced_reference_gauge_keeps_the_product_and_recovers_exact_match():
    rng = torch.Generator().manual_seed(341)
    output = torch.randn(3, 19, 5, generator=rng, dtype=torch.float64)
    value = torch.randn(3, 5, 21, generator=rng, dtype=torch.float64)
    rotation = torch.linalg.qr(torch.randn(3, 5, 5, generator=rng, dtype=torch.float64)).Q
    ref_o = (output @ rotation.transpose(-1, -2)) / 2.5
    ref_v = (rotation @ value) * 2.5
    aligned_o, aligned_v = aligned(output, value, ref_o, ref_v, balance=True)
    torch.testing.assert_close(aligned_o, ref_o)
    torch.testing.assert_close(aligned_v, ref_v)
    torch.testing.assert_close(aligned_o @ aligned_v, output @ value)


def test_affine_gauge_changes_latent_scales_without_changing_product():
    rng = torch.Generator().manual_seed(245)
    initial_o = torch.randn(15, 4, generator=rng, dtype=torch.float64)
    initial_v = torch.randn(4, 17, generator=rng, dtype=torch.float64)
    scale = torch.tensor([1.1, 0.7, 1.2, 0.9], dtype=torch.float64)
    reference_o, reference_v = initial_o / scale, initial_v * scale[:, None]
    aligned_o, aligned_v = aligned(initial_o, initial_v, reference_o, reference_v, balance=True)
    final_o, final_v = refine_gauge(aligned_o, aligned_v, reference_o, reference_v)
    torch.testing.assert_close(final_o @ final_v, initial_o @ initial_v)
    initial_displacement = (aligned_o - reference_o).square().sum() + (aligned_v - reference_v).square().sum()
    final_displacement = (final_o - reference_o).square().sum() + (final_v - reference_v).square().sum()
    assert final_displacement < .01 * initial_displacement


def test_gqa_views_stack_each_query_head_sharing_the_value_rows():
    hidden, kv, fanout, dim = 7, 2, 3, 4
    output = torch.arange(hidden * kv * fanout * dim).reshape(hidden, kv * fanout * dim)
    value = torch.arange(kv * dim * hidden).reshape(kv * dim, hidden)
    grouped_o, grouped_v = pack(output, value, kv, fanout, dim)
    for group in range(kv):
        expected_v = value[group * dim:(group + 1) * dim]
        torch.testing.assert_close(grouped_v[group], expected_v)
        for local_head in range(fanout):
            head = group * fanout + local_head
            expected_o = output[:, head * dim:(head + 1) * dim]
            torch.testing.assert_close(grouped_o[group, local_head * hidden:(local_head + 1) * hidden], expected_o)
    restored_o, restored_v = unpack(grouped_o, grouped_v, kv, fanout, dim)
    torch.testing.assert_close(restored_o, output)
    torch.testing.assert_close(restored_v, value)


def test_physical_product_reduces_residual_on_biorthogonal_teacher_subspaces():
    # Equal-size teacher subspaces with no overlap make the spurious mixed terms visible.
    a = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    t = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    ao, to = a.transpose(-1, -2), t.transpose(-1, -2)
    plain = torch.lerp(ao, to, .75), torch.lerp(a, t, .75)
    output, score = merge_group_outputs((ao, a), (to, t), plain)
    assert output["product"][0].dtype == torch.bfloat16
    assert output["product"][1].dtype == torch.bfloat16
    assert score["product_residual"].item() < score["plain_residual"].item()
    assert score["product_residual"].item() < score["gauge_residual"].item()
    torch.testing.assert_close(score["rank_floor"], torch.tensor([.25**2]))


def test_per_head_guard_limits_actual_bf16_displacement():
    plain = torch.tensor([[[1.0, 2.0]]]), torch.tensor([[[1.0], [2.0]]])
    product = torch.tensor([[[1.6, 2.6]]]), torch.tensor([[[0.4], [1.4]]])
    radius = torch.tensor([.04], dtype=torch.float64)
    coefficient, output, value = guard(product, plain, radius)
    assert 0.1 < coefficient.item() < 0.2
    assert 0.03 < squared_distance(output, value, *plain).item() <= .04
