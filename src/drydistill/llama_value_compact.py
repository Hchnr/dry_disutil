"""Load Llama checkpoints with true compact values and native-width Q/K."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def load_llama_value_compact(path, device):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
    from transformers.models.llama.modeling_llama import LlamaAttention, apply_rotary_pos_emb
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    width = getattr(config, "drydistill_value_width", None)
    head_dim = config.head_dim
    if (config.model_type != "llama" or not isinstance(width, int) or not 0 < width < head_dim
            or config.attention_bias or not config.tie_word_embeddings
            or config.num_attention_heads % config.num_key_value_heads):
        raise ValueError("Expected a tied, bias-free native Llama GQA model with an explicit reduced value width")

    class ThinValuesAttention(LlamaAttention):
        def __init__(self, cfg, layer_index):
            super().__init__(cfg, layer_index)
            self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * width, bias=False)
            self.o_proj = nn.Linear(cfg.num_attention_heads * width, cfg.hidden_size, bias=False)

        def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
            size = hidden_states.shape[:-1]
            query = self.q_proj(hidden_states).view(*size, -1, self.head_dim).transpose(1, 2)
            key = self.k_proj(hidden_states).view(*size, -1, self.head_dim).transpose(1, 2)
            value = self.v_proj(hidden_states).view(*size, -1, width).transpose(1, 2)
            query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
            if past_key_values is not None:
                key, value = past_key_values.update(key, value, self.layer_idx)
            # SDPA receives its native equal-width head tensors, retaining the fused backend.
            kernel_value = F.pad(value, (0, self.head_dim - width))
            context, weights = sdpa_attention_forward(
                self, query, key, kernel_value, attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling, **kwargs,
            )
            active = context[..., :width].reshape(*size, -1).contiguous()
            return self.o_proj(active), weights

    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        for index, layer in enumerate(model.model.layers):
            layer.self_attn = ThinValuesAttention(config, index)
    state = load_file(Path(path) / "model.safetensors")
    if any(value.dtype != torch.bfloat16 for value in state.values()):
        raise ValueError("The compact checkpoint should use native BF16 parameter storage")
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if set(missing) != {"lm_head.weight"} or unexpected:
        raise ValueError(f"Non-strict compact Llama load: {missing}, {unexpected}")
    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.eval().to(device=device)
    mapping_path = Path(path) / "mapping.json"
    if mapping_path.exists():
        metadata = json.loads(mapping_path.read_text())
        if sum(p.numel() for p in model.parameters()) != metadata["parameters"]:
            raise ValueError("Physical compact Llama parameter count differs from the checkpoint receipt")
    return model
