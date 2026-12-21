import numpy as np
import torch

from scripts import olmo31_global_teacher_tangent as tangent


def test_path_positions_include_true_end_without_scoring_padding():
    indices, labels = tangent.positions([2, 5, 8], list(range(10, 52)), torch.device("cpu"), 6)
    assert indices[:3].tolist() == [2, 3, 4]
    assert indices[-2:].tolist() == [43, 44]
    assert labels[0] == 10 and labels[-1] == 51
    assert len(indices) == len(labels) + 1


def test_promotions_weight_domains_and_preserve_late_down_cap():
    def row(domain, vector, kind="promotion"):
        return {"domain": domain, "gradient": vector.tolist(), "fold": "train", "kind": kind}

    base = np.eye(len(tangent.LABELS))
    code = -base[1]
    math = -base[11]
    protected = base[1]
    plan = {"trust_ridge": .4, "protect_ridge": 7.}
    training = [row("math", math), row("code", code), row("code", protected, "protection")]
    step = tangent.solve(training, np.ones(len(base)), plan)
    repeated = tangent.solve(training + [row("math", math)] * 8, np.ones(len(base)), plan)
    assert np.allclose(step, repeated, atol=1e-10)
    assert step[11] == .25
    assert 0 < step[1] < .1
    assert np.count_nonzero(step) == 2


def test_maximin_protects_both_domains_and_is_scale_invariant():
    from scripts import olmo31_global_teacher_maximin as maximin

    n = len(tangent.LABELS)
    axes = np.eye(n)
    math = -8*axes[0] + 2*axes[1]
    code = axes[0] - axes[1]
    original = .2*np.ones(n)

    def rows(gradient_math):
        return [
            {"domain": domain, "kind": kind, "fold": "train", "gradient": vec.tolist()}
            for domain, kind, vec in (
                ("math", "promotion", gradient_math), ("code", "promotion", code),
                ("math", "protection", axes[3]), ("code", "protection", axes[4]),
            )
        ]

    selected, value = maximin.solve(rows(math), np.ones(n), original, .3)
    scaled, value_scaled = maximin.solve(rows(20*math), np.ones(n), original, .3)
    assert np.allclose(selected, scaled, atol=1e-8)
    assert np.isclose(value, value_scaled)
    assert value > 0 and selected @ math < 0 and selected @ code < 0
    assert selected[3] <= 1e-8 and selected[4] <= 1e-8
    assert selected @ selected <= original @ original + 1e-8
