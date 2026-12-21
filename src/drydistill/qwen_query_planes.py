"""Load real row-sliced Qwen2 queries with original RoPE and GQA shapes."""

from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from torch import nn
from torch.nn.functional import linear
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig


def retained_query_rows(heads, head_dim, removed_planes):
    half = head_dim // 2
    removed_planes = list(removed_planes)
    if (head_dim % 2 or not removed_planes or removed_planes != sorted(set(removed_planes))
            or removed_planes[0] < 0 or removed_planes[-1] >= heads * half):
        raise ValueError("Invalid physical query RoPE planes")
    removed_rows = set()
    for plane in removed_planes:
        head, axis = divmod(plane, half)
        row = head * head_dim + axis
        removed_rows.update((row, row + half))
    return [row for row in range(heads * head_dim) if row not in removed_rows]


class BiasFilledQuery(nn.Module):
    """Keep each removed Q coordinate as a constant without a stored weight row."""

    def __init__(self, hidden, heads, head_dim, removed_planes, *, device=None, dtype=None):
        super().__init__()
        keep = retained_query_rows(heads, head_dim, removed_planes)
        self.in_features = hidden
        self.out_features = heads * head_dim
        self.weight = nn.Parameter(torch.empty(len(keep), hidden, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(self.out_features, device=device, dtype=dtype))
        buffer_device = "cpu" if self.weight.is_meta else self.weight.device
        self.register_buffer("keep", torch.tensor(keep, device=buffer_device), persistent=False)

    def forward(self, hidden):
        active = linear(hidden, self.weight, self.bias.index_select(0, self.keep))
        result = self.bias.expand(*active.shape[:-1], self.out_features).clone()
        return result.index_copy_(-1, self.keep, active)


def load_qwen_query_planes(path, device):
    path = Path(path)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    planes = cfg.drydistill_qwen_query_planes
    widths = cfg.intermediate_sizes
    if (cfg.model_type != "qwen2" or not cfg.tie_word_embeddings or cfg.num_attention_heads % cfg.num_key_value_heads
            or not len(planes) == len(widths) == cfg.num_hidden_layers or any(width <= 0 for width in widths)):
        raise ValueError("Expected the original tied Qwen2 GQA model and physical widths")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for layer, remove, width in zip(model.model.layers, planes, widths, strict=True):
            attention = layer.self_attn
            old_query = attention.q_proj
            attention.q_proj = BiasFilledQuery(cfg.hidden_size, cfg.num_attention_heads, attention.head_dim, remove,
                                              device=old_query.weight.device, dtype=old_query.weight.dtype)
            if width != cfg.intermediate_size:
                layer.mlp.gate_proj = nn.Linear(cfg.hidden_size, width, bias=False, device="meta")
                layer.mlp.up_proj = nn.Linear(cfg.hidden_size, width, bias=False, device="meta")
                layer.mlp.down_proj = nn.Linear(width, cfg.hidden_size, bias=False, device="meta")
                layer.mlp.intermediate_size = width
    state = load_file(path / "model.safetensors")
    if "lm_head.weight" in state or any(tensor.dtype != torch.bfloat16 for tensor in state.values()):
        raise ValueError("The physical checkpoint must store one BF16 tied embedding")
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if set(missing) != {"lm_head.weight"} or unexpected:
        raise ValueError(f"Compact query state does not match the model: {missing}, {unexpected}")
    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.to(device=device).eval()
    if (model.lm_head.weight is not model.model.embed_tokens.weight
            or sum(p.numel() for p in model.parameters()) != sum(t.numel() for t in state.values())):
        raise ValueError("The physical embedding tie or count is incorrect")
    return model
