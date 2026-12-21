import runpy
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/osscar_ffn.py"))


def test_profile_must_realize_exact_budget():
    widths = runner["widths_for_model"]
    assert widths(3, 10, 7, [5, 8, 8]) == [5, 8, 8]
    with pytest.raises(ValueError, match="parameter budget"):
        widths(3, 10, 7, [5, 8, 9])


def test_dense_materialization_reproduces_masked_mlp():
    torch.manual_seed(0)
    mlp = make_teacher().model.layers[0].mlp
    with torch.no_grad():
        mlp.down_proj.weight[:, [2, 3, 5]] = 0
    x = torch.randn(8, 16)
    expected = mlp(x)
    keep, triplet = runner["kept_weights"](mlp, 21)
    assert set(range(24)) - set(keep.tolist()) == {2, 3, 5}
    runner["install_weights"](mlp, triplet)
    assert mlp.down_proj.weight.shape == (16, 21)
    torch.testing.assert_close(mlp(x), expected)


def make_teacher():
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
    return Qwen2ForCausalLM(cfg).eval()


@torch.inference_mode()
def test_sequential_forward_matches_native_decoder_before_pruning():
    net = make_teacher()
    ids = torch.tensor([[0, 4, 1], [1, 9, 4]])
    hidden, args = runner["context"](net, ids)
    for layer in net.model.layers:
        hidden = layer(hidden, **args)
    torch.testing.assert_close(net.model.norm(hidden), net.model(ids, use_cache=False).last_hidden_state)


def test_pinned_solver_rejects_unverified_source(tmp_path):
    for name in runner["UPSTREAM"]["sha256"]:
        (tmp_path / name).write_text("bad")
    with pytest.raises(ValueError, match="pinned commit"):
        runner["official_solver"](tmp_path)
