"""Store fewer FFN up rows while retaining all gate and down channels."""

from pathlib import Path
from unittest.mock import patch

from accelerate import init_empty_weights
from safetensors.torch import load_file
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from . import qwen_rank128_compact_value as compact

INDICES = "ffn_up_alias_indices.safetensors"


class UpAliasSwiGLU(nn.Module):
    """Reconstruct selected up responses from retained original up channels."""

    def __init__(self, original, targets, parents, device=None):
        super().__init__()
        hidden = original.up_proj.in_features
        width = original.up_proj.out_features
        targets, parents = targets.cpu().long(), parents.cpu().long()
        if (not len(targets) or not targets.equal(targets.unique(sorted=True))
                or parents.ndim != 2 or parents.shape[0] != len(targets)):
            raise ValueError("Invalid up-row aliases")
        keep_mask = torch.ones(width, dtype=torch.bool)
        keep_mask[targets] = False
        keep = keep_mask.nonzero().flatten()
        if (targets.min() < 0 or targets.max() >= width or parents.min() < 0 or parents.max() >= width
                or not bool(keep_mask[parents].all())
                or not bool((parents.sort(dim=1).values.diff(dim=1) != 0).all())):
            raise ValueError("Every alias must have distinct retained ordinary physical parents")
        parent_rows = torch.searchsorted(keep, parents)
        self.width = width
        self.register_buffer("target_rows", targets, persistent=False)
        self.register_buffer("kept_rows", keep, persistent=False)
        self.register_buffer("parent_rows", parent_rows, persistent=False)
        self.gate_proj = original.gate_proj
        self.up_proj = nn.Linear(hidden, len(keep), bias=False, device=device, dtype=torch.bfloat16)
        self.down_proj = original.down_proj
        self.act_fn = original.act_fn
        self.up_coefficients = nn.Parameter(torch.empty(parents.shape, device=device, dtype=torch.bfloat16),
                                            requires_grad=False)

    def forward(self, state):
        up = self.up_proj(state)
        selected = up[..., self.parent_rows].float()
        aliases = (selected * self.up_coefficients.float()).sum(-1).to(up.dtype)
        full = up.new_empty((*up.shape[:-1], self.width))
        full.index_copy_(-1, self.kept_rows, up)
        full.index_copy_(-1, self.target_rows, aliases)
        return self.down_proj(self.act_fn(self.gate_proj(state)) * full)


@torch.inference_mode()
def install_for_test(original, targets, parents, coefficients):
    device = original.up_proj.weight.device
    result = UpAliasSwiGLU(original, targets, parents, device).to(device)
    result.up_proj.weight.copy_(original.up_proj.weight[result.kept_rows])
    result.up_coefficients.copy_(coefficients)
    return result.eval()


def load_body(path, device):
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    meta = cfg.ffn_up_alias
    if (cfg.model_type != "qwen2" or not cfg.tie_word_embeddings
            or len(cfg.intermediate_sizes) != cfg.num_hidden_layers):
        raise ValueError("Expected the physical Qwen2 shared vocabulary model")
    ids = load_file(Path(path)/INDICES)
    keys = {f"{i}/{key}" for i in meta["layers"] for key in ("targets","parents")}
    if set(ids) != keys:
        raise ValueError("The full-width aliases do not match the checkpoint descriptor")
    with init_empty_weights(include_buffers=False):
        net = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for i, (layer, width) in enumerate(zip(net.model.layers,cfg.intermediate_sizes,strict=True)):
            mlp=layer.mlp
            if width!=cfg.intermediate_size:
                mlp.gate_proj=nn.Linear(cfg.hidden_size,width,bias=False,device="meta")
                mlp.up_proj=nn.Linear(cfg.hidden_size,width,bias=False,device="meta")
                mlp.down_proj=nn.Linear(width,cfg.hidden_size,bias=False,device="meta")
                mlp.intermediate_size=width
            if i in meta["layers"]:
                targets,parents=[ids[f"{i}/{key}"] for key in ("targets","parents")]
                if parents.shape[-1]!=meta["parents_per_row"]:
                    raise ValueError("Invalid persisted alias width")
                layer.mlp=UpAliasSwiGLU(mlp,targets,parents,"meta")
        compact.install_modules(net,cfg.compact_value)
    tensors=load_file(Path(path)/"model.safetensors")
    missing,unexpected=net.load_state_dict(tensors,strict=False,assign=True)
    if set(missing)!={"lm_head.weight"} or unexpected or any(x.dtype!=torch.bfloat16 for x in tensors.values()):
        raise ValueError("Original-shape SwiGLU gate/down or compact up payload failed")
    net.tie_weights()
    net.generation_config=GenerationConfig.from_pretrained(path,local_files_only=True)
    if sum(x.numel() for x in net.parameters())!=sum(x.numel() for x in tensors.values()):
        raise ValueError("The loaded model does not have the exported BF16 count")
    return net.to(device).eval()


def load_ffn_up_alias(path,device,vocab_state):
    with patch.object(compact,"load_variable",load_body):
        return compact.load_qwen_rank128_compact_value(path,device,vocab_state)
