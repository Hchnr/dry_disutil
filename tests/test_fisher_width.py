import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from drydistill.fisher_width import (
    collect_sketch,
    fisher_individual,
    fisher_joint,
    project_removals,
    score_probe,
    search_joint,
)


def test_signed_log_probability_score_has_teacher_fisher_second_moment():
    scores = torch.tensor([-1.1, 0.7]).expand(65536, 1, 2).clone().requires_grad_(True)
    log_prob = scores.log_softmax(dim=-1)
    prob = log_prob.detach().exp()
    g = torch.Generator().manual_seed(20261218)
    derivative = torch.autograd.grad(score_probe(log_prob, prob, g), scores)[0]
    direction = torch.tensor([1.0, -0.5])
    expected = prob[0, 0].prod() * (direction[0] - direction[1]).square()
    torch.testing.assert_close((derivative @ direction).square().mean(), expected, rtol=0.04, atol=0)


def test_width_projection_matches_dense_direction_and_full_width_has_zero():
    torch.manual_seed(3)
    h = torch.randn(2, 4, 5)
    g = torch.randn(2, 4, 3)
    down = torch.randn(3, 5)
    remove = torch.tensor(
        [
            [[1, 0, 1, 1, 1], [1, 0, 0, 1, 0], [0, 0, 0, 0, 0]],
            [[0, 1, 1, 1, 1], [0, 1, 0, 0, 1], [0, 0, 0, 0, 0]],
        ],
        dtype=torch.float32,
    )
    actual = project_removals(g, h, down, remove)
    expected = -(((h[:, None] * remove[:, :, None]) @ down.T) * g[:, None]).sum(dim=(2, 3))
    torch.testing.assert_close(actual, expected.T)
    torch.testing.assert_close(actual[-1], torch.zeros_like(actual[-1]))


def test_joint_fisher_includes_cancellation_and_checked_search_can_reject_it():
    a = np.array([[1.5, 0.3], [-1.5, 0.1]])
    assert fisher_individual(a.reshape(2, 2, 1, 1)).sum() > 0
    assert fisher_joint(a.reshape(2, 2, 1, 1), [0, 0]) == 0
    loss = {(2, 2): 1.0, (1, 3): 0.32, (3, 1): 0.34}
    truth = {(2, 2): 1.0, (1, 3): 2.0, (3, 1): 0.5}
    best, _, _ = search_joint([2, 2], [1, 2, 3], lambda ws: loss[tuple(ws)], rounds=2)
    checked, _, count = search_joint(
        [2, 2], [1, 2, 3], lambda ws: loss[tuple(ws)], rounds=2, verify=lambda ws: truth[tuple(ws)]
    )
    assert best == [1, 3]
    assert checked == [3, 1]
    assert count > 1


def test_frozen_tiny_qwen_produces_nonzero_sketch_without_teacher_grads():
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(20261218)
    net = Qwen2ForCausalLM(cfg).eval()
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    sketch, masks, log_prob = collect_sketch(net, tokens, torch.tensor([0, 2]), [12, 24], 4, 17)
    assert sketch.shape == (2, 2, 4, 2)
    assert np.isfinite(sketch).all()
    assert np.any(sketch[:, 0])
    assert not np.any(sketch[:, 1])
    assert all(not p.requires_grad and p.grad is None for p in net.parameters())
    assert len(masks) == 2
    assert log_prob.shape == (2, 2, 32)
