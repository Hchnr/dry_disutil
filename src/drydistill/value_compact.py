"""Factor and truncate the complete per-head OLMo value-output operator."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .query_compact import read_weights
from .single_export import file_hash
from .single_probe import dump


class CompactValues(nn.Linear):
    def __init__(self, in_features, widths, head_dim, **kwargs):
        super().__init__(in_features, sum(widths), bias=False, **kwargs)
        self.output_size = len(widths) * head_dim
        self.register_buffer("keep", value_indices(widths, head_dim), persistent=False)

    def forward(self, hidden):
        active = F.linear(hidden, self.weight)
        full = active.new_zeros((*active.shape[:-1], self.output_size))
        return full.index_copy_(-1, self.keep, active)


class CompactOutput(nn.Linear):
    def __init__(self, out_features, widths, head_dim, **kwargs):
        super().__init__(sum(widths), out_features, bias=False, **kwargs)
        self.register_buffer("keep", value_indices(widths, head_dim), persistent=False)

    def forward(self, hidden):
        return F.linear(hidden.index_select(-1, self.keep), self.weight)


def value_indices(widths, head_dim):
    return torch.tensor([head * head_dim + i for head, rank in enumerate(widths) for i in range(rank)])


def product_factors(value, output):
    """Balanced factors of O @ V from head-shaped matrices and small SVDs."""
    out_basis, out_triangular = torch.linalg.qr(output)
    in_basis, in_triangular = torch.linalg.qr(value.mT)
    left, spectrum, right = torch.linalg.svd(out_triangular @ in_triangular.mT, full_matrices=False)
    scale = spectrum.sqrt()
    return (scale[..., None] * (right @ in_basis.mT), (out_basis @ left) * scale[..., None, :], spectrum)


def allocate(spectrum, width, mode):
    layers, heads, dimension = spectrum.shape
    if not 0 < width <= dimension:
        raise ValueError("Invalid target value width")
    if mode == "uniform":
        return [[width] * heads for _ in range(layers)]
    # Estimate fractional discarded operator energy relative to the layer's total.
    power = spectrum.double().square()
    power = power / power.sum(dim=(1, 2), keepdim=True).clamp_min(1e-24)
    power[..., 0] = torch.inf
    drops = (dimension - width) * layers * heads
    # A stable sort on reversed ranks drops a suffix even for repeated singular values.
    paid = power.flip(-1).reshape(-1).argsort(stable=True)[:drops] // dimension
    return (dimension - torch.bincount(paid, minlength=layers * heads)).view(layers, heads).tolist()


def install_value_modules(net, ranks):
    cfg = net.config
    if cfg.model_type != "olmo3" or cfg.attention_bias or cfg.num_attention_heads != cfg.num_key_value_heads:
        raise ValueError("Compact values require bias-free OLMo with one value head for each query head")
    if len(ranks) != cfg.num_hidden_layers:
        raise ValueError("Missing value ranks")
    for layer, widths in zip(net.model.layers, ranks, strict=True):
        attn = layer.self_attn
        dim = attn.head_dim
        if len(widths) != cfg.num_attention_heads or any(not 0 < rank <= dim for rank in widths):
            raise ValueError("Invalid per-head ranks")
        if all(rank == dim for rank in widths):
            continue
        attn.v_proj = CompactValues(
            attn.v_proj.in_features, widths, dim, device=attn.v_proj.weight.device, dtype=attn.v_proj.weight.dtype,
        )
        attn.o_proj = CompactOutput(
            attn.o_proj.out_features, widths, dim, device=attn.o_proj.weight.device, dtype=attn.o_proj.weight.dtype,
        )


@torch.inference_mode()
def export(args):
    src = args.source
    cfg = json.loads((src / "config.json").read_text())
    heads = cfg["num_attention_heads"]
    if (
        cfg["model_type"] != "olmo3" or cfg["num_key_value_heads"] != heads
        or cfg.get("attention_bias", False) or cfg.get("compact_value") or args.output.resolve() == src.resolve()
    ):
        raise ValueError("Expected a separate, bias-free OLMo checkpoint with standard value projections")
    state = read_weights(src)
    original_count = sum(weight.numel() for weight in state.values())
    blocks, spectra = [], []
    for i in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{i}.self_attn."
        v = state[prefix + "v_proj.weight"].to(device=args.device, dtype=torch.float32)
        o = state[prefix + "o_proj.weight"].to(device=args.device, dtype=torch.float32)
        first, second, spectrum = product_factors(v.view(heads, -1, v.shape[-1]), o.view(o.shape[0], heads, -1).transpose(0, 1))
        blocks.append((first.cpu(), second.cpu()))
        spectra.append(spectrum.cpu())
        print("factored attention block", i + 1, flush=True)
    spectrum = torch.stack(spectra)
    ranks = allocate(spectrum, args.width, args.allocation)
    for i, (first, second) in enumerate(blocks):
        prefix = f"model.layers.{i}.self_attn."
        v, o = state[prefix + "v_proj.weight"], state[prefix + "o_proj.weight"]
        per_head_value, per_head_output = [], []
        dim = spectrum.shape[-1]
        for j, rank in enumerate(ranks[i]):
            if rank == dim:
                per_head_value.append(v[j * dim : (j + 1) * dim])
                per_head_output.append(o[:, j * dim : (j + 1) * dim])
            else:
                per_head_value.append(first[j, :rank].to(v.dtype))
                per_head_output.append(second[j, :, :rank].to(o.dtype))
        state[prefix + "v_proj.weight"] = torch.cat(per_head_value).contiguous()
        state[prefix + "o_proj.weight"] = torch.cat(per_head_output, dim=1).contiguous()
    cfg["compact_value"] = ranks
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "mapping.json"
    manifest.unlink(missing_ok=True)
    dump(output / "config.json", cfg)
    for name in (
        "generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt",
        "vocab.json", "chat_template.jinja", "special_tokens_map.json",
    ):
        if (src / name).is_file():
            shutil.copyfile(src / name, output / name)
    target = output / "model.safetensors"
    temp = target.with_suffix(".tmp")
    save_file(state, temp, metadata={"format": "pt"})
    temp.replace(target)
    energy = spectrum.double().square()
    removed = torch.arange(energy.shape[-1]) >= torch.tensor(ranks)[..., None]
    params = sum(weight.numel() for weight in state.values())
    dump(
        manifest,
        {
            "source": str(src),
            "source_hashes": {
                name: file_hash(src / name)
                for name in ("config.json", "source.json", "mapping.json")
                if (src / name).is_file()
            },
            "model_sha256": file_hash(target),
            "original_parameters": original_count,
            "parameters": params,
            "mean_width": args.width,
            "allocation": args.allocation,
            "removed_operator_energy": float(energy[removed].sum() / energy.sum()),
            "calibration_tokens": 0,
            "forward_passes": 0,
            "backward_steps": 0,
        },
    )
    print("READY", output, params, "saved", original_count - params, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--allocation", choices=("uniform", "energy"), required=True)
    parser.add_argument("--device", default="cuda:7")
    export(parser.parse_args())
