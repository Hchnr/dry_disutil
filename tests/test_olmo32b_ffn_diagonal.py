from pathlib import Path

import torch
from transformers import Olmo3Config, Olmo3ForCausalLM

from drydistill.weight_moments import Gaussian


def test_gqa_marginal_attention_matches_dense_diagonal_reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from olmo32b_ffn_diagonal import Marginals, attention_marginals
    from olmo32b_ffn_profiles import attention_gqa

    config = Olmo3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        tie_word_embeddings=False,
    )
    model = Olmo3ForCausalLM(config).eval()
    mean = torch.linspace(-0.6, 0.5, 32)
    variance = torch.linspace(0.05, 0.7, 32)
    with torch.inference_mode():
        state, _ = attention_gqa(Gaussian(mean, torch.diag(variance)), model.model.layers[0])
        diagonal = attention_marginals(Marginals(mean, variance), model.model.layers[0])
    torch.testing.assert_close(state.mean, diagonal.mean)
    torch.testing.assert_close(state.covariance.diagonal(), diagonal.variance)


def test_diagonal_transport_matches_diagonal_of_dense_pullback(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from olmo32b_ffn_diagonal import Marginals, normalize_metric, pull_diagonal

    transform = torch.tensor([[0.4, -0.2, 0.7], [0.2, 0.1, 0.1], [-0.1, 0.4, 0.2]])
    mean = torch.tensor([0.7, -0.5, 0.6])
    variance = torch.tensor([0.4, 0.1, 0.8])
    weights = torch.tensor([0.30, 0.33, 0.37])
    norm = torch.nn.Module()
    norm.weight = torch.nn.Parameter(torch.tensor([0.8, 1.0, 1.2]))
    norm.variance_epsilon = 1e-5
    gain = Marginals(mean, variance).rms_gain(norm)
    energy = (mean.square() + variance).sum() + len(gain) * norm.variance_epsilon
    derivative = torch.diag(gain) - torch.outer(gain * mean, mean) / energy
    jacobian = torch.eye(len(mean)) + 0.25 * (derivative @ transform)
    expected = normalize_metric((jacobian.T @ torch.diag(weights) @ jacobian).diagonal())
    actual = pull_diagonal(transform, mean, variance, weights, norm, 0.25)
    torch.testing.assert_close(actual, expected)
