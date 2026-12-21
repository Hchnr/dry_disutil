"""Native two-matrix language head and a strict loader for factored OLMo 3 students."""

import json
from pathlib import Path

from torch import nn


class FactoredOutput(nn.Module):
    """Project through a narrower hidden state without materializing the dense head."""

    def __init__(self, hidden_size, vocab_size, rank, *, device=None, dtype=None):
        super().__init__()
        if not 0 < rank or rank * (hidden_size + vocab_size) >= hidden_size * vocab_size:
            raise ValueError("The output head factors must reduce the parameter count")
        shape = {"bias": False, "device": device, "dtype": dtype}
        self.project = nn.Linear(hidden_size, rank, **shape)
        self.readout = nn.Linear(rank, vocab_size, **shape)

    def forward(self, states):
        return self.readout(self.project(states))


def load_factored_olmo(path, device):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    from .query_compact import install_compact_projections, validate_compact_gains

    path = Path(path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type != "olmo3" or config.tie_word_embeddings or hasattr(config, "compact_value"):
        raise ValueError("The factored output loader requires an untied OLMo 3 model")
    widths = getattr(config, "intermediate_sizes", [config.intermediate_size] * config.num_hidden_layers)
    if len(widths) != config.num_hidden_layers or any(w <= 0 for w in widths):
        raise ValueError("Invalid FFN width metadata")
    plans = {
        projection: getattr(config, name)
        for projection, name in (("q", "compact_query"), ("k", "compact_key"))
        if hasattr(config, name)
    }
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        for layer, width in zip(model.model.layers, widths, strict=True):
            if width == config.intermediate_size:
                continue
            mlp = layer.mlp
            mlp.gate_proj = nn.Linear(config.hidden_size, width, bias=False, device="meta")
            mlp.up_proj = nn.Linear(config.hidden_size, width, bias=False, device="meta")
            mlp.down_proj = nn.Linear(width, config.hidden_size, bias=False, device="meta")
            mlp.intermediate_size = width
        install_compact_projections(model, plans)
        model.lm_head = FactoredOutput(config.hidden_size, config.vocab_size, config.output_head_rank)
    state = load_file(path / "model.safetensors")
    model.load_state_dict(state, strict=True, assign=True)
    validate_compact_gains(model, plans)
    if (path / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    if sum(p.numel() for p in model.parameters()) != sum(t.numel() for t in state.values()):
        raise ValueError("The factored checkpoint parameter count does not match its tensors")
    metadata = path / "mapping.json"
    if metadata.is_file() and sum(p.numel() for p in model.parameters()) != json.loads(
        metadata.read_text()
    )["parameters"]:
        raise ValueError("The physical count does not match the construction receipt")
    return model.to(device=device).eval()
