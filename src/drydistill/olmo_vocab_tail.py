"""Load one-sided vocabulary factors in an untied OLMo 3 checkpoint."""

import json
from pathlib import Path

import torch
from torch import nn

from .query_compact import install_compact_projections, validate_compact_gains
from .qwen_vocab_subspace import SubspaceInput, SubspaceOutput


def load_vocab_tail(path, device):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    path = Path(path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    receipt = json.loads((path / "mapping.json").read_text())
    state = load_file(path / "model.safetensors")
    if config.model_type != "olmo3" or config.tie_word_embeddings:
        raise ValueError("The loader requires an untied OLMo 3 checkpoint")

    widths = config.intermediate_sizes
    role = receipt["factor_side"]
    if role not in ("input", "head") or len(widths) != config.num_hidden_layers or min(widths) <= 0:
        raise ValueError("Invalid one-sided factor configuration")
    projection_plans = {"q": config.compact_query, "k": config.compact_key}
    prefix = "model.embed_tokens" if role == "input" else "lm_head"
    weight, basis, coefficients = (state[f"{prefix}.{kind}"] for kind in ("weight", "basis", "coefficients"))
    logical_rows = torch.tensor(receipt["logical_rows"], dtype=torch.long)
    full, rank, size = weight.size(0), basis.size(0), config.vocab_size
    if (logical_rows.shape != (size,) or logical_rows.sort().values.tolist() != list(range(size))
            or weight.shape != (full, config.hidden_size) or basis.shape != (rank, config.hidden_size)
            or coefficients.shape != (size - full, rank)
            or (weight.numel() + basis.numel() + coefficients.numel()) >= size * config.hidden_size
            or any(x.dtype != torch.bfloat16 for x in (weight, basis, coefficients))):
        raise ValueError("The physical tensors or logical vocabulary are inconsistent")

    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        for layer, width in zip(model.model.layers, widths, strict=True):
            if width != config.intermediate_size:
                layer.mlp.gate_proj = nn.Linear(config.hidden_size, width, bias=False, device="meta")
                layer.mlp.up_proj = nn.Linear(config.hidden_size, width, bias=False, device="meta")
                layer.mlp.down_proj = nn.Linear(width, config.hidden_size, bias=False, device="meta")
                layer.mlp.intermediate_size = width
        install_compact_projections(model, projection_plans)
        physical = [nn.Parameter(torch.empty_like(tensor, device="meta"), requires_grad=False)
                    for tensor in (weight, basis, coefficients)]
        if role == "input":
            model.set_input_embeddings(SubspaceInput(*physical, logical_rows))
        else:
            model.set_output_embeddings(SubspaceOutput(*physical, logical_rows))

    model.load_state_dict(state, strict=True, assign=True)
    validate_compact_gains(model, projection_plans)
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != receipt["parameters"] or count != sum(tensor.numel() for tensor in state.values()):
        raise ValueError("Unexpected model parameter count")
    if (path / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    return model.to(device=device).eval()
