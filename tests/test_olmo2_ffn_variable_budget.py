import itertools
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, Olmo2Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo2_ffn_variable_budget import allocate_blocks
from olmo2_plane_validation import load_checkpoint
from score_olmo2_ffn_variable_budget import load_variable


def test_exact_block_allocator_minimizes_monotone_prefix_cost():
    marginal = [[0.4, 0.7, 0.9], [0.3, 0.6, 3.0], [0.1, 2.0, 3.0]]
    feasible = [x for x in itertools.product(range(4), repeat=3) if sum(x) == 4]
    optimum = min(feasible, key=lambda x: sum(sum(row[:n]) for row, n in zip(marginal, x, strict=True)))
    assert allocate_blocks(marginal, 4) == list(optimum) == [1, 2, 1]
    assert allocate_blocks([[0.5, 0.5], [0.5, 0.5]], 2) == [2, 0]


@torch.inference_mode()
def test_loader_keeps_native_uniform_logits_and_loads_true_mixed_widths(tmp_path):
    cfg = Olmo2Config(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, attention_bias=False,
                      tie_word_embeddings=False)
    cfg.compact_query = [None, None]
    source = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    old, varied = tmp_path / "uniform", tmp_path / "mixed"
    cfg.save_pretrained(old)
    state = {key: value.contiguous() for key, value in source.state_dict().items()}
    save_file(state, old / "model.safetensors")
    ids = torch.tensor([[1, 2, 5, 2, 9]])
    original = load_checkpoint(old, "cpu")
    equivalent = load_variable(old, "cpu", [32, 32])
    assert torch.equal(original(ids, use_cache=False).logits, equivalent(ids, use_cache=False).logits)
    assert equivalent.model.rotary_emb.inv_freq.dtype == torch.float32

    widths = [24, 16]
    cfg.intermediate_sizes = widths
    cfg.save_pretrained(varied)
    for i, width in enumerate(widths):
        for role in ("gate", "up", "down"):
            key = f"model.layers.{i}.mlp.{role}_proj.weight"
            weight = state[key]
            state[key] = (weight[:, :width] if role == "down" else weight[:width]).contiguous()
    save_file(state, varied / "model.safetensors")
    mixed = load_variable(varied, "cpu")
    assert [layer.mlp.up_proj.out_features for layer in mixed.model.layers] == widths
    assert [layer.mlp.down_proj.in_features for layer in mixed.model.layers] == widths
    assert mixed(ids, use_cache=False).logits.shape == (1, ids.shape[1], cfg.vocab_size)
