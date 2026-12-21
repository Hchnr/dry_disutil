"""Load compact Qwen2 GQA values alongside the existing rank-128 vocabulary."""

from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file
import torch
from torch import nn

from . import value_compact
from .qwen_gqa_value import CompactBiasedValues
from .qwen_input_complement import attach_input_complement, checkpoint_manifest, load_qwen_input_complement
from .qwen_morphology_tail_residual import MorphologyTailOutput
from .qwen_vocab_subspace import SubspaceInput, restore_subspace_vocabulary
from .width_search import load_variable


def install_modules(model, widths):
    cfg = model.config
    if (cfg.model_type != "qwen2" or cfg.num_attention_heads % cfg.num_key_value_heads
            or len(widths) != len(model.model.layers)):
        raise ValueError("Expected native Qwen2 grouped value widths")
    repetitions = cfg.num_attention_heads // cfg.num_key_value_heads
    for layer, ranks in zip(model.model.layers, widths, strict=True):
        attn = layer.self_attn
        if len(ranks) != cfg.num_key_value_heads or not all(0 < r <= attn.head_dim for r in ranks):
            raise ValueError("Invalid physical compact value rank")
        if all(r == attn.head_dim for r in ranks):
            continue
        options = {"device":attn.v_proj.weight.device,"dtype":attn.v_proj.weight.dtype}
        attn.v_proj = CompactBiasedValues(cfg.hidden_size, ranks, attn.head_dim, **options)
        query_ranks = [r for r in ranks for _ in range(repetitions)]
        attn.o_proj = value_compact.CompactOutput(cfg.hidden_size, query_ranks, attn.head_dim, **options)
        if attn.v_proj.weight.device.type != "meta":
            attn.v_proj.keep = attn.v_proj.keep.to(attn.v_proj.weight.device)
            attn.o_proj.keep = attn.o_proj.keep.to(attn.o_proj.weight.device)


@torch.inference_mode()
def load_qwen_rank128_compact_value(path, device, staged_state=None):
    """Load physical compact projections without allocating dense V/O weights."""
    path = Path(path)
    with patch.object(value_compact,"install_value_modules",install_modules):
        if staged_state is None:
            return load_qwen_input_complement(path,device)
        info = checkpoint_manifest(path)
        model = restore_subspace_vocabulary(load_variable(path,device),path)
    state = load_file(staged_state,device=device)
    old = model.get_input_embeddings()
    c = nn.Parameter(state["coefficients"],requires_grad=False)
    model.set_input_embeddings(SubspaceInput(old.weight,old.basis,c,old.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(old.weight,old.basis,c,old.logical_rows,state["directions"],state["indices"],state["correction"]))
    attach_input_complement(model)
    if sum(p.numel() for p in model.parameters()) != info["parameters"]:
        raise ValueError("Compact native compute model has the wrong physical parameter count")
    return model.eval()
