import torch

from drydistill import rope_gain_merge as merge
from drydistill import rope_projection_merge as projection


def phase_operators(words, rows):
    q, k = (weights * gains.double()[..., None]
            for weights, gains in zip(rows, words.split(2, dim=-1), strict=True))
    outer = q[:, :, None, :, None] * k[:, None, :, None, :]
    return torch.stack((outer[:, 0, 0] + outer[:, 1, 1], -outer[:, 0, 1] + outer[:, 1, 0]), dim=1)


def test_gain_objective_matches_explicit_teacher_operator_average():
    gen = torch.Generator().manual_seed(7681)
    teachers = tuple(torch.randn(3, 4, generator=gen).bfloat16() for _ in range(2))
    rows = tuple(tuple(torch.randn(3, 2, 6, generator=gen).double() for _ in range(2)) for _ in range(3))
    mid = ((teachers[0].float() + teachers[1].float()) / 2).bfloat16()
    changes = mid.clone()
    changes[0, :2] = teachers[1][0, :2]
    metric, gradient, loss = merge.objective(mid, teachers, rows[2], rows[:2])
    target = .5 * (phase_operators(teachers[0], rows[0]) + phase_operators(teachers[1], rows[1]))
    explicit_base = (phase_operators(mid, rows[2]) - target).square().sum((1, 2, 3))
    explicit_changed = (phase_operators(changes, rows[2]) - target).square().sum((1, 2, 3))
    torch.testing.assert_close(loss, explicit_base)
    torch.testing.assert_close(merge.loss_change(changes, mid, metric, gradient), explicit_changed - explicit_base)


def test_only_bf16_ties_move_and_phase_loss_does_not_increase():
    one = torch.tensor(1., dtype=torch.bfloat16)
    up = torch.nextafter(one, torch.tensor(float("inf"), dtype=torch.bfloat16))
    left = torch.tensor([[1., 1., -1., 1.], [1., 1., 1., 1.]], dtype=torch.bfloat16)
    right = torch.tensor([[up, 1., -up, up], [1., 1., 1., 1.]], dtype=torch.bfloat16)
    target = (left.double() + right.double()) / 2
    midpoint = target.bfloat16()
    alt, mask = merge.tie_alternatives(left, right, midpoint)
    assert mask.tolist() == [[True, False, True, True], [False, False, False, False]]
    grad = torch.tensor([[0., -1., -3., -2.], [1., 0., 1., 0.]], dtype=torch.float64)
    metric = torch.eye(4, dtype=torch.float64).expand(2, 4, 4)
    chosen = merge.select_ties(midpoint, alt, metric, grad)
    assert torch.equal((chosen.double() - target).abs(), (midpoint.double() - target).abs())
    assert torch.equal(chosen[~mask], midpoint[~mask])
    assert (merge.loss_change(chosen, midpoint, metric, grad) <= 0).all()


def test_complex_rank_one_projection_uses_the_optimum_singular_direction():
    gen = torch.Generator().manual_seed(26542)
    parts = [torch.randn(4, 6, generator=gen, dtype=torch.complex128) for _ in range(4)]
    code, math = parts[:2], parts[2:]
    midpoint = tuple((a + b) / 2 for a, b in zip(code, math, strict=True))
    result, tail = projection.rank_one_average(code, math, midpoint)

    def kernel(pair):
        q, k = pair
        return q.unsqueeze(-1) * k.conj().unsqueeze(-2)

    target = (kernel(code) + kernel(math)) / 2
    expected = torch.linalg.svdvals(target)[:, 1:].square().sum(dim=-1)
    actual = (kernel(result) - target).abs().square().sum(dim=(-1, -2))
    torch.testing.assert_close(tail, expected)
    torch.testing.assert_close(actual, expected)


def test_bf16_factorization_preserves_original_row_norm_before_rounding():
    parent = torch.tensor([[[3., 4.], [0., 2.]]], dtype=torch.bfloat16)
    gain = torch.tensor([[1., -1.]], dtype=torch.bfloat16)
    desired = torch.tensor([[3. + 0.j, 4. - 4.j]], dtype=torch.complex128)
    output, new_gain, valid = projection.rounded_with_row_norm(desired, parent, gain, torch.tensor(2.))
    assert valid.item()
    assert torch.equal(output, parent)
    assert torch.equal(new_gain.float(), torch.tensor([[2., -4.]]))
