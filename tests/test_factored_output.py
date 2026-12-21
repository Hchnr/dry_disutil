import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Olmo3Config, Olmo3ForCausalLM

from drydistill.factored_output import load_factored_olmo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo_head_moment_factor import factors, protected_spectrum


def test_factor_preserves_relative_logits_on_both_protected_mean_directions():
    gen = torch.Generator().manual_seed(313)
    weights = torch.randn(17, 8, generator=gen, dtype=torch.float64)
    means = torch.randn(2, 8, generator=gen, dtype=torch.float64)
    scale = torch.linspace(0.4, 2, 8, dtype=weights.dtype)
    probabilities = torch.rand(17, generator=gen, dtype=weights.dtype)
    probabilities /= probabilities.sum()

    basis = protected_spectrum(weights, means, probabilities, scale)
    project, readout, _ = factors(weights, scale, basis, 4)

    centered_logits = (means @ weights.T).log_softmax(dim=-1)
    compressed_logits = (means @ project.T @ readout.T).log_softmax(dim=-1)
    torch.testing.assert_close(compressed_logits, centered_logits)
    assert sum(t.numel() for t in (project, readout)) < weights.numel()


@torch.inference_mode()
def test_independent_factored_checkpoint_runs_forward_and_generation(tmp_path):
    cfg = Olmo3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=2, vocab_size=32, layer_types=["full_attention"],
                      attention_bias=False, tie_word_embeddings=False, pad_token_id=0, eos_token_id=1)
    dense = Olmo3ForCausalLM(cfg).to(torch.bfloat16).eval()
    cfg.output_head_rank = 8
    cfg.intermediate_sizes = [24]
    cfg.save_pretrained(tmp_path)
    state = dense.state_dict()
    key = "model.layers.0.mlp."
    for name in ("gate_proj.weight", "up_proj.weight"):
        state[key + name] = state[key + name][:24].clone()
    state[key + "down_proj.weight"] = state[key + "down_proj.weight"][:, :24].clone()
    weight = state.pop("lm_head.weight")
    state["lm_head.project.weight"] = torch.eye(16, dtype=weight.dtype)[:8].clone()
    state["lm_head.readout.weight"] = weight[:, :8].clone()
    save_file(state, tmp_path / "model.safetensors")

    model = load_factored_olmo(tmp_path, "cpu")
    ids = torch.tensor([[2, 7, 9]])
    hidden = model.model(ids).last_hidden_state
    expected = (hidden[..., :8] @ weight[:, :8].T)
    torch.testing.assert_close(model(ids).logits, expected)
    assert model.generate(ids, max_new_tokens=1).shape == (1, 4)
    assert sum(p.numel() for p in model.parameters()) == sum(t.numel() for t in state.values())
