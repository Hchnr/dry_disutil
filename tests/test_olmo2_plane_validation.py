import argparse
import json
import runpy
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import Olmo2Config, Olmo2ForCausalLM


def test_olmo2_f32_original_and_both_native_bf16_exports(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    code = runpy.run_path(str(scripts / "olmo2_plane_validation.py"))
    config = Olmo2Config(
        hidden_size=192, intermediate_size=512, num_hidden_layers=2, num_attention_heads=8,
        num_key_value_heads=8, vocab_size=256, attention_bias=False, tie_word_embeddings=False,
        max_position_embeddings=256,
    )
    source = tmp_path / "teacher"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261218)
        model = Olmo2ForCausalLM(config)
    with torch.no_grad():
        for layer in model.model.layers:
            for role in ("q", "k"):
                getattr(layer.self_attn, f"{role}_norm").weight[:24].zero_()
                getattr(layer.self_attn, f"{role}_proj").weight[:24].zero_()
        # Leave a partially inactive plane so an exact row budget need not be a multiple of four.
        model.model.layers[0].self_attn.q_norm.weight[24].zero_()
        model.model.layers[0].self_attn.q_proj.weight[24].zero_()
    model.save_pretrained(source)
    (source / "source.json").write_text('{"synthetic": true}')
    Tokenizer(WordLevel({"[UNK]": 0, "token": 1}, unk_token="[UNK]")).save(str(source / "tokenizer.json"))
    tokens = torch.arange(42).view(1, -1)
    with torch.inference_mode():
        original = code["load_checkpoint"](source, "cpu")
        teacher_logits = original(tokens, use_cache=False).logits
    for mode in ("conservative", "moment"):
        target = tmp_path / mode
        code["export"](argparse.Namespace(teacher=source, output=target, mode=mode, device="cpu"))
        with torch.inference_mode():
            reloaded = code["load_checkpoint"](target, "cpu")
            logits = reloaded(tokens, use_cache=False).logits
        mapping = json.loads((target / "mapping.json").read_text())
        assert torch.isfinite(logits).all() and logits.dtype == torch.bfloat16
        assert sum(p.numel() for p in reloaded.parameters()) == mapping["parameters"]
        assert mapping["parameters"] < mapping["original_parameters"]
        if mode == "conservative":
            torch.testing.assert_close(logits, teacher_logits, rtol=0, atol=0)
