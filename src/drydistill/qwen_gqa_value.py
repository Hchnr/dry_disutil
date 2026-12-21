"""Load physically narrowed Qwen2 values through native GQA and RoPE."""

from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from .value_compact import CompactOutput, value_indices


class CompactBiasedValues(nn.Linear):
    """Reconstruct native value-head width from compact, biased value projections."""

    def __init__(self, width, ranks, head_dim, **kwargs):
        super().__init__(width, sum(ranks), bias=True, **kwargs)
        self.full_width = len(ranks) * head_dim
        self.register_buffer("keep", value_indices(ranks, head_dim), persistent=False)

    def forward(self, hidden):
        active = F.linear(hidden, self.weight, self.bias)
        return active.new_zeros((*active.shape[:-1], self.full_width)).index_copy_(-1, self.keep, active)


def load_qwen_gqa_value(path, device):
    path = Path(path)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    ranks = cfg.drydistill_gqa_value_widths
    if (cfg.model_type != "qwen2" or not cfg.tie_word_embeddings or len(ranks) != cfg.num_hidden_layers
            or cfg.num_attention_heads % cfg.num_key_value_heads):
        raise ValueError("Expected the tied-embedding Qwen2 GQA checkpoint")
    repetitions = cfg.num_attention_heads // cfg.num_key_value_heads
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for layer, widths in zip(model.model.layers, ranks, strict=True):
            attn = layer.self_attn
            d = attn.head_dim
            if len(widths) != cfg.num_key_value_heads or any(not 0 < width <= d for width in widths):
                raise ValueError("Invalid shared value widths")
            query_ranks = [width for width in widths for _ in range(repetitions)]
            options = {"device": attn.v_proj.weight.device, "dtype": attn.v_proj.weight.dtype}
            attn.v_proj = CompactBiasedValues(cfg.hidden_size, widths, d, **options)
            attn.o_proj = CompactOutput(cfg.hidden_size, query_ranks, d, **options)
    state = load_file(path / "model.safetensors")
    if any(tensor.dtype != torch.bfloat16 for tensor in state.values()) or "lm_head.weight" in state:
        raise ValueError("The exported weights must be BF16 with one tied embedding matrix")
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if set(missing) != {"lm_head.weight"} or unexpected:
        raise ValueError(f"Changed compact state keys: missing={missing}, unexpected={unexpected}")
    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.to(device=device).eval()
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise ValueError("The physical vocabulary tie was lost")
    return model
