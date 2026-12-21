import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Olmo3Config, Olmo3ForCausalLM
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.eval_data import sha256


def test_physical_variable_width_preserves_the_dense_zero_row_control(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_olmo32b_ffn import load_variable_sharded

    source = tmp_path / "teacher"
    overlay = tmp_path / "student"
    source.mkdir()
    overlay.mkdir()
    cfg = Olmo3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    torch.manual_seed(1)
    teacher = Olmo3ForCausalLM(cfg).bfloat16().eval()
    teacher.model.rotary_emb = Olmo3RotaryEmbedding(cfg)
    with torch.no_grad():
        teacher.model.layers[0].mlp.down_proj.weight[:, :4].zero_()
    cfg.save_pretrained(source)
    (source / "source.json").write_text('{"fixture": true}')
    state = dict(teacher.named_parameters())
    filename = "model-00001-of-00001.safetensors"
    save_file(state, source / filename)
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(state, filename)})
    )
    changed = {}
    for side in ("gate", "up", "down"):
        name = f"model.layers.0.mlp.{side}_proj.weight"
        weight = state[name]
        changed[name] = (weight[:, 4:] if side == "down" else weight[4:]).contiguous()
    save_file(changed, overlay / filename)
    (overlay / "overlay.json").write_text(
        json.dumps(
            {
                "source_sha256": sha256(source / "source.json"),
                "ffn_widths": [60, 64],
                "projections": {},
                "replacement_index": dict.fromkeys(changed, filename),
                "sha256": {filename: sha256(overlay / filename)},
            }
        )
    )
    loaded = load_variable_sharded(source, ["cpu", "cpu"], 1, overlay)
    assert loaded.model.layers[0].mlp.gate_proj.weight.shape == (60, 32)
    assert (
        sum(p.numel() for p in teacher.parameters()) - sum(p.numel() for p in loaded.parameters())
        == 4 * 3 * 32
    )
    ids = torch.arange(8).view(1, -1)
    with torch.inference_mode():
        torch.testing.assert_close(teacher(ids, use_cache=False).logits, loaded(ids, use_cache=False).logits)
