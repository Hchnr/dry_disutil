"""Measure true single-token BF16 first-block response on every transferred vocabulary row."""

import argparse
from pathlib import Path

import olmo32b_vocab_branch_metric as work
import torch
from safetensors.torch import load_file
from torch.nn import functional as F


def rms(x, weight, eps):
    values = x.float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return weight * normalized.to(x.dtype)


def first_block(x, weights, config):
    groups, heads = config["num_key_value_heads"], config["num_attention_heads"]
    value = F.linear(x, weights["self_attn.v_proj"])
    value = value.unflatten(-1, (groups, -1)).repeat_interleave(heads // groups, dim=-2).flatten(-2)
    attended = F.linear(value, weights["self_attn.o_proj"])
    attention = rms(attended, weights["post_attention_layernorm"], config["rms_norm_eps"])
    incoming = x + attention
    gate = F.silu(F.linear(incoming, weights["mlp.gate_proj"]))
    up = F.linear(incoming, weights["mlp.up_proj"])
    out = rms(F.linear(gate * up, weights["mlp.down_proj"]), weights["post_feedforward_layernorm"], config["rms_norm_eps"])
    return {"attention_before_rms": attended, "attention_after_rms": attention,
            "attention_residual_sum": incoming, "ffn_after_rms": out, "layer_residual_sum": incoming + out}


@torch.inference_mode()
def audit(device):
    report = work.REPORT
    original = work.base.read(report / "protocol.json")
    construction = work.base.read(report / "construction.json")
    cfg = work.base.read(work.PARENT / "config.json")
    ids = sorted(original["mask"])
    weight_names = ("self_attn.v_proj", "self_attn.o_proj", "post_attention_layernorm", "mlp.gate_proj",
                    "mlp.up_proj", "mlp.down_proj", "post_feedforward_layernorm")
    with work.loader.TensorShards(work.PARENT, work.loader.source_index(work.PARENT)) as shards:
        source = shards.weight(work.PREFIX + "weight")[ids].to(device)
        weights = {name: shards.weight("model.layers.0." + name + ".weight").to(device) for name in weight_names}
    models = {}
    for role, proof in construction["roles"].items():
        folder = Path(proof["folder"])

        def read(name):
            if work.shared.sha256(folder / name) != proof["files"][name]:
                raise ValueError("The compact factors changed since construction")
            return load_file(folder / name, device=str(device))

        common = read("embedding_common.safetensors")
        layout = read("embedding_indices.safetensors")
        factors = read("embedding_coefficients.safetensors")
        exact, basis, gain = (common[work.PREFIX + name] for name in ("weight", "basis", "gain"))
        models[role] = work.FoldedInput(exact, basis, factors[work.PREFIX + "coefficients"],
                                       layout["layout"].long(), layout["parents"], gain)
    errors = {}
    for old, tail in zip(source.split(512), torch.tensor(ids, device=device).split(512), strict=True):
        reference = first_block(old, weights, cfg)
        arms = {name: first_block(model(tail), weights, cfg) for name, model in models.items()}
        for name, layer in reference.items():
            batch = torch.stack([(layer.float() - arms[role][name].float()).square().sum(-1) for role in work.ROLES])
            errors.setdefault(name, []).append(batch.cpu())
    summary = {}
    for name, values in errors.items():
        a, b = torch.cat(values, dim=1).double()
        summary[name] = {work.ROLES[0]: float(a.sum()), work.ROLES[1]: float(b.sum()),
                         "row_tangent_vs_shared_pct": float(100 * (b.sum() / a.sum() - 1)),
                         "rows_improved": int((b < a).sum()), "rows_equal": int((b == a).sum())}
    work.shared.save(report / "actual_first_branch.json", {"rows": len(source), "roles": list(work.ROLES),
                                                           "construction_sha256": work.shared.sha256(report / "construction.json"),
                                                           "comparison": summary})
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    audit(torch.device(args.device))
