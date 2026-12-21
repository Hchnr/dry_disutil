"""Compact the shared linear input of one Qwen SwiGLU gate/up pair."""

from pathlib import Path
from unittest.mock import patch

from accelerate import init_empty_weights
from safetensors.torch import load_file
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from . import qwen_rank128_compact_value as compact


def wy(reflectors):
    """Represent the product of BF16-defined Householder reflections in FP32."""
    y = reflectors.float().contiguous()
    r = y.shape[1]
    triangular = y.new_zeros((r, r))
    gram = y.T @ y
    tau = 2 / gram.diagonal()
    for k in range(r):
        triangular[:k, k] = -(triangular[:k, :k] @ gram[:k, k]) * tau[k]
        triangular[k, k] = tau[k]
    return y, (y @ triangular).contiguous()


def rotate(x, y, product):
    return x - (x @ product) @ y.T


class CompactInputSwiGLU(nn.Module):
    """Share one derived thin rotation before the two original gated projections."""

    def __init__(self, original, removed, columns, device=None):
        super().__init__()
        width, hidden = original.gate_proj.out_features, original.gate_proj.in_features
        if removed <= 0 or removed >= hidden or columns not in (hidden - removed, hidden):
            raise ValueError("Invalid shared FFN input-reduction geometry")
        self.dropped = hidden - columns
        self.reflectors = nn.Parameter(torch.empty((hidden, removed), dtype=torch.bfloat16, device=device),
                                       requires_grad=False)
        self.gate_proj = nn.Linear(columns, width, bias=False, dtype=torch.bfloat16, device=device)
        self.up_proj = nn.Linear(columns, width, bias=False, dtype=torch.bfloat16, device=device)
        self.down_proj = original.down_proj
        self.act_fn = original.act_fn
        self.register_buffer("runtime_y", None, persistent=False)
        self.register_buffer("runtime_product", None, persistent=False)

    @torch.inference_mode()
    def build_runtime(self):
        self.runtime_y, self.runtime_product = wy(self.reflectors)

    def forward(self, hidden):
        if self.runtime_y is None or self.runtime_product is None:
            raise ValueError("The native FFN input rotation has not been initialized")
        kept = rotate(hidden.float(), self.runtime_y, self.runtime_product)[..., self.dropped:].to(hidden.dtype)
        return self.down_proj(self.act_fn(self.gate_proj(kept)) * self.up_proj(kept))


@torch.inference_mode()
def from_weights(original, reflectors, full=False):
    hidden = original.gate_proj.in_features
    dropped = 0 if full else reflectors.shape[1]
    out = CompactInputSwiGLU(original, reflectors.shape[1], hidden - dropped, original.gate_proj.weight.device)
    out.reflectors.copy_(reflectors)
    out.build_runtime()
    for src, dst in ((original.gate_proj, out.gate_proj), (original.up_proj, out.up_proj)):
        rotated = rotate(src.weight.float(), out.runtime_y, out.runtime_product)
        dst.weight.copy_(rotated[:, dropped:].to(torch.bfloat16))
    return out.eval()


def _load_body(path, device):
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    layer_index = cfg.compact_ffn_input["layer"]
    removed = cfg.compact_ffn_input["removed"]
    if (cfg.model_type != "qwen2" or not cfg.tie_word_embeddings or not 0 <= layer_index < cfg.num_hidden_layers
            or len(cfg.intermediate_sizes) != cfg.num_hidden_layers):
        raise ValueError("Unsupported compact shared FFN input checkpoint")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for i, (layer, width) in enumerate(zip(model.model.layers, cfg.intermediate_sizes, strict=True)):
            mlp = layer.mlp
            if width != cfg.intermediate_size:
                mlp.gate_proj = nn.Linear(cfg.hidden_size, width, bias=False, device="meta")
                mlp.up_proj = nn.Linear(cfg.hidden_size, width, bias=False, device="meta")
                mlp.down_proj = nn.Linear(width, cfg.hidden_size, bias=False, device="meta")
                mlp.intermediate_size = width
            if i == layer_index:
                layer.mlp = CompactInputSwiGLU(mlp, removed, cfg.hidden_size - removed, "meta")
        compact.install_modules(model, cfg.compact_value)
    state = load_file(Path(path) / "model.safetensors")
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if set(missing) != {"lm_head.weight"} or unexpected or any(x.dtype != torch.bfloat16 for x in state.values()):
        raise ValueError("Physical compact-input BF16 tensors did not match native modules")
    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    if sum(x.numel() for x in model.parameters()) != sum(x.numel() for x in state.values()):
        raise ValueError("Native compact FFN parameter count differs from the saved body")
    model = model.to(device).eval()
    model.model.layers[layer_index].mlp.build_runtime()
    return model


def load_compact_ffn_input(path, device, vocab_state):
    """Use the independently indexed compact-input disk package and original vocabulary."""
    with patch.object(compact, "load_variable", _load_body):
        return compact.load_qwen_rank128_compact_value(path, device, vocab_state)
