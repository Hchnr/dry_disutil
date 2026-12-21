"""Factorize a SwiGLU block while preserving its original nonlinear width."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM


class SharedFactorSwiGLU(nn.Module):
    def __init__(self, width, channels, input_rank, output_rank):
        super().__init__()
        self.input_factor = nn.Linear(width, input_rank, bias=False)
        self.gate_proj = nn.Linear(input_rank, channels, bias=False)
        self.up_proj = nn.Linear(input_rank, channels, bias=False)
        self.output_factor = nn.Linear(channels, output_rank, bias=False)
        self.down_proj = nn.Linear(output_rank, width, bias=False)

    def forward(self, hidden):
        reduced = self.input_factor(hidden)
        intermediate = F.silu(self.gate_proj(reduced)) * self.up_proj(reduced)
        return self.down_proj(self.output_factor(intermediate))


def symmetric_basis(gram, rank):
    return torch.linalg.eigh(gram)[1][:, -rank:].contiguous()


def factor_weights(gate, up, down, input_rank, output_rank, examples=None, product_metric=False):
    """Solve the two rank constraints using a shared input subspace."""
    g, u, d = (tensor.float() for tensor in (gate, up, down))
    if product_metric and examples is None:
        raise ValueError("The product metric requires dense teacher inputs")
    if examples is None:
        leading = symmetric_basis(g.T @ g + u.T @ u, input_rank)
        input_factor, basis = leading.T, leading
        output_covariance = d @ d.T
    else:
        inputs, outputs = (value.float() for value in examples)
        metric = inputs.T @ inputs / len(inputs)
        metric.diagonal().add_(0.02 * metric.diagonal().mean().clamp_min(1e-12))
        transform = torch.linalg.cholesky(metric)
        if product_metric:
            gate_values, up_values = F.linear(inputs, g), F.linear(inputs, u)
            sigmoid = gate_values.sigmoid()
            derivative = sigmoid * (1 + gate_values * (1 - sigmoid))
            output_energy = d.square().sum(0)
            g_weight = (derivative * up_values).square().mean(0) * output_energy
            u_weight = F.silu(gate_values).square().mean(0) * output_energy
            scale = (g_weight.mean() + u_weight.mean()).clamp_min(1e-12)
            gram = (g.T @ (g * (g_weight / scale)[:, None])
                    + u.T @ (u * (u_weight / scale)[:, None]))
        else:
            gram = g.T @ g + u.T @ u
        leading = symmetric_basis(transform.T @ gram @ transform, input_rank)
        input_factor = torch.linalg.solve_triangular(transform.T, leading, upper=True).T
        basis = transform @ leading
        output_covariance = outputs.T @ outputs / len(outputs)
    output_basis = symmetric_basis(output_covariance, output_rank)
    factors = {
        "input_factor.weight": input_factor,
        "gate_proj.weight": g @ basis,
        "up_proj.weight": u @ basis,
        "output_factor.weight": output_basis.T @ d,
        "down_proj.weight": output_basis,
    }
    return {name: value.to(gate.dtype).contiguous() for name, value in factors.items()}


def load_shared_factor_qwen(folder, device):
    """Load the standalone factor checkpoint with strict shape and key checks."""
    folder = Path(folder)
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    ranks = json.loads((folder / "config.json").read_text())["shared_swiglu_factors"]
    if (config.model_type != "qwen2" or config.hidden_act != "silu" or not config.tie_word_embeddings
            or sorted(ranks) != ["input_rank", "output_rank"]):
        raise ValueError("Expected the declared tied Qwen2 SwiGLU architecture")
    with torch.device("meta"):
        net = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        for layer in net.model.layers:
            layer.mlp = SharedFactorSwiGLU(config.hidden_size, config.intermediate_size, **ranks)
    tensors = load_file(str(folder / "model.safetensors"), device=str(device))
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
    net.load_state_dict(tensors, strict=True, assign=True)
    net.model.rotary_emb = type(net.model.rotary_emb)(config, device=device)
    net.tie_weights()
    if net.get_output_embeddings().weight is not net.get_input_embeddings().weight:
        raise ValueError("The output vocabulary stopped sharing its original weights")
    return net.eval()
