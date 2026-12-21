import json

import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from drydistill.qwen_ffn_shared_factors import factor_weights, load_shared_factor_qwen


def test_full_rank_factor_checkpoint_reloads_and_preserves_logits(tmp_path):
    torch.manual_seed(19)
    width = 16
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=width,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    teacher = Qwen2ForCausalLM(config).eval()
    source = teacher.model.layers[0].mlp
    sample = torch.randn(32, width)
    tokens = torch.tensor([[4, 8, 15, 16, 23, 13]])
    with torch.inference_mode():
        factors = factor_weights(source.gate_proj.weight, source.up_proj.weight, source.down_proj.weight,
                                 width, width, (sample, source(sample)), product_metric=True)
        state = {name: tensor.contiguous() for name, tensor in teacher.state_dict().items()
                 if ".mlp." not in name and name != "lm_head.weight"}
        state.update({f"model.layers.0.mlp.{key}": value for key, value in factors.items()})
        save_file(state, tmp_path / "model.safetensors")
        config.save_pretrained(tmp_path)
        target = tmp_path / "config.json"
        stored = json.loads(target.read_text())
        stored["shared_swiglu_factors"] = {"input_rank": width, "output_rank": width}
        target.write_text(json.dumps(stored))
        recovered = load_shared_factor_qwen(tmp_path, torch.device("cpu"))
        assert recovered.get_output_embeddings().weight is recovered.get_input_embeddings().weight
        torch.testing.assert_close(recovered(tokens).logits, teacher(tokens).logits, atol=1e-6, rtol=1e-5)
