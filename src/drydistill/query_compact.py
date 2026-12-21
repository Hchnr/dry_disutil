"""Remove OLMo Query and Key rows while optionally preserving their RMS energy."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .single_export import file_hash
from .single_probe import dump

PROJECTION_CONFIGS = {"q": "compact_query", "k": "compact_key"}


class CompactProjection(nn.Module):
    """Produce dense head coordinates from a reduced trainable projection."""

    def __init__(self, in_features, out_features, keep, rank, device=None, dtype=None, diagonal=False):
        super().__init__()
        keep = list(keep)
        if not keep or keep != sorted(set(keep)) or keep[0] < 0 or keep[-1] >= out_features:
            raise ValueError("Invalid attention projection indices")
        if not int(diagonal) <= rank < out_features - len(keep):
            raise ValueError("The additional RMS rows must save parameters")
        self.weight = nn.Parameter(torch.empty(len(keep) + rank, in_features, device=device, dtype=dtype))
        indices_device = "cpu" if self.weight.is_meta else self.weight.device
        self.register_buffer("keep", torch.tensor(keep, device=indices_device), persistent=False)
        self.out_features = out_features
        self.rank = rank
        self.diagonal = diagonal
        retained = set(keep)
        self.energy_slot = next(i for i in range(out_features) if i not in retained)

    def forward(self, hidden):
        thin = F.linear(hidden, self.weight[:-1] if self.diagonal else self.weight)
        active = thin[..., : self.keep.numel()]
        projected = thin.new_zeros((*thin.shape[:-1], self.out_features))
        projected.index_copy_(-1, self.keep, active)
        if self.rank:
            # The stock RMSNorm includes this coordinate in its scalar denominator.
            # Its zero gain prevents any contribution to attention logits.
            energy = thin[..., self.keep.numel() :].float().square().sum(-1)
            if self.diagonal:
                energy = energy + hidden.float().square() @ self.weight[-1].float().square()
            projected[..., self.energy_slot] = energy.sqrt().to(projected.dtype)
        return projected


CompactQuery = CompactProjection


def query_weights(weight, gain, remove, rank, seed, diagonal=False):
    keep = (~remove).nonzero(as_tuple=True)[0]
    retained = weight[keep]
    if rank:
        drops = weight[remove].float()
        directions = rank - int(diagonal)
        sketch = weight.new_zeros((0, weight.shape[1]))
        if directions:
            sketch_size = min(directions + 8, *drops.shape)
            devices = [weight.device.index] if weight.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                _, singular, right = torch.pca_lowrank(drops, q=sketch_size, center=False, niter=3)
            sketch = (singular[:directions, None] * right[:, :directions].T).to(weight.dtype)
        if diagonal:
            remainder = drops.square().sum(0) - sketch.float().square().sum(0)
            sketch = torch.cat((sketch, remainder.clamp_min(0).sqrt()[None, :].to(weight.dtype)))
        retained = torch.cat((retained, sketch))
    gains = gain.masked_fill(remove, 0)
    return retained, gains, keep


def query_mask(weight, gain, method, max_gain, max_norm):
    norms = weight.float().norm(dim=1)
    remove = gain.float().abs() < max_gain
    if method == "guarded":
        remove &= norms < max_norm
    elif method == "magnitude":
        count = int(remove.sum())
        remove = torch.zeros_like(remove)
        remove[norms.argsort(stable=True)[:count]] = True
    return remove, norms


def install_compact_projections(net, plans):
    if net.config.model_type != "olmo3" or net.config.attention_bias:
        raise ValueError("Compact projections require bias-free OLMo attention")
    for name, entries in plans.items():
        if len(entries) != net.config.num_hidden_layers:
            raise ValueError(f"Expected one {name} projection entry per layer")
        attr = f"{name}_proj"
        for layer, plan in zip(net.model.layers, entries, strict=True):
            if plan is None:
                continue
            original = getattr(layer.self_attn, attr)
            projection = CompactProjection(
                original.in_features, original.out_features, plan["keep"], plan["rank"],
                original.weight.device, original.weight.dtype, plan.get("diagonal", False),
            )
            setattr(layer.self_attn, attr, projection)


def validate_compact_gains(net, names):
    for layer in net.model.layers:
        for name in names:
            projection = getattr(layer.self_attn, f"{name}_proj")
            if not isinstance(projection, CompactProjection):
                continue
            gain = getattr(layer.self_attn, f"{name}_norm").weight
            drop = torch.ones_like(gain, dtype=torch.bool)
            drop[projection.keep] = False
            if torch.count_nonzero(gain[drop]):
                raise ValueError(f"Discarded {name} coordinates need zero RMS gain")


def read_weights(source):
    index = source / "model.safetensors.index.json"
    if not index.exists():
        return load_file(source / "model.safetensors")
    weight_map = json.loads(index.read_text())["weight_map"]
    weights = {}
    for shard in sorted(set(weight_map.values())):
        weights.update(load_file(source / shard))
    if set(weights) != set(weight_map):
        raise ValueError("Weights do not match the source index")
    return weights


def compact_layers(state, name, num_layers, gain_threshold, norm_threshold, args):
    plans, records = [], []
    for i in range(num_layers):
        prefix = f"model.layers.{i}.self_attn.{name}"
        weight_key = prefix + "_proj.weight"
        gain_key = prefix + "_norm.weight"
        weight = state[weight_key].to(args.device)
        gain = state[gain_key].to(args.device)
        remove, norms = query_mask(weight, gain, args.method, gain_threshold, norm_threshold)
        count = int(remove.sum())
        if not count:
            plans.append(None)
            records.append({"layer": i + 1, "removed": 0, "rank": 0})
            continue
        if count == len(gain):
            raise ValueError(f"Cannot discard every {name} coordinate in layer {i + 1}")
        rank = min(args.rank, count - 1, weight.shape[1])
        retained_for_rms = 0
        if rank and args.rms_repair == "retain":
            available = remove.nonzero(as_tuple=True)[0]
            preserve = available[norms[available].argsort(descending=True, stable=True)[:rank]]
            remove[preserve] = False
            count -= rank
            retained_for_rms, rank = rank, 0
        diagonal = rank > 0 and args.rms_repair == "diagonal"
        new_weight, new_gain, keep = query_weights(weight, gain, remove, rank, args.seed + i, diagonal)
        state[weight_key] = new_weight.cpu().contiguous()
        state[gain_key] = new_gain.cpu().contiguous()
        energy = norms.square()
        records.append(
            {
                "layer": i + 1,
                "removed": count,
                "rank": rank,
                "retained_for_rms": retained_for_rms,
                "max_removed_gain": float(gain[remove].abs().max()),
                "deleted_weight_energy_share": float(energy[remove].sum() / energy.sum()),
                "rms_sketch_energy_share": float(new_weight[len(keep) :].float().square().sum() / energy[remove].sum().clamp_min(1e-30)),
            }
        )
        plans.append({"keep": keep.tolist(), "rank": rank, "diagonal": diagonal})
        print(name.upper(), i + 1, "removed", count, "RMS rows", rank, flush=True)
    return plans, records


@torch.inference_mode()
def export(args):
    if args.rank < 0:
        raise ValueError("Expected a nonnegative rank")
    if len(set(args.projections)) != len(args.projections):
        raise ValueError("Projection names must be unique")
    config = json.loads((args.source / "config.json").read_text())
    if config["model_type"] != "olmo3" or config.get("attention_bias", False):
        raise ValueError("Expected a bias-free OLMo source")
    if args.output.resolve() == args.source.resolve():
        raise ValueError("Output must differ from the source")
    thresholds = {}
    for name in args.projections:
        if config.get(PROJECTION_CONFIGS[name]) is not None:
            raise ValueError(f"Source {name} projection is already compacted")
        gain = args.key_gain if name == "k" and args.key_gain is not None else args.gain
        norm = args.key_norm if name == "k" and args.key_norm is not None else args.norm
        if not 0 < gain or not 0 < norm:
            raise ValueError(f"Expected positive {name} thresholds")
        thresholds[name] = (gain, norm)

    state = read_weights(args.source)
    original_count = sum(weight.numel() for weight in state.values())
    summaries = {}
    for name, (gain, norm) in thresholds.items():
        plans, records = compact_layers(state, name, config["num_hidden_layers"], gain, norm, args)
        config[PROJECTION_CONFIGS[name]] = plans
        summaries[name] = {"gain_threshold": gain, "norm_threshold": norm, "layers": records}

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "mapping.json"
    manifest.unlink(missing_ok=True)
    dump(output / "config.json", config)
    for name in (
        "generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt",
        "vocab.json", "chat_template.jinja", "special_tokens_map.json",
    ):
        if (args.source / name).is_file():
            shutil.copyfile(args.source / name, output / name)
    path = output / "model.safetensors"
    partial = path.with_suffix(".tmp")
    save_file(state, partial, metadata={"format": "pt"})
    partial.replace(path)
    count = sum(weight.numel() for weight in state.values())
    dump(
        manifest,
        {
            "source": str(args.source),
            "source_hashes": {
                name: file_hash(args.source / name)
                for name in ("config.json", "source.json", "mapping.json")
                if (args.source / name).is_file()
            },
            "model_sha256": file_hash(path),
            "parameters": count,
            "original_parameters": original_count,
            "method": args.method,
            **(summaries["q"] if tuple(args.projections) == ("q",) else {}),
            "projections": summaries,
            "requested_rms_rank": args.rank,
            "rms_repair": args.rms_repair,
            "seed": args.seed,
            "calibration_tokens": 0,
            "forward_passes": 0,
            "backward_steps": 0,
        },
    )
    print("READY", output, count, "saved", original_count - count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--method", choices=("guarded", "gain", "magnitude"), required=True)
    parser.add_argument("--projections", choices=("q", "k"), nargs="+", default=("q",))
    parser.add_argument("--gain", type=float, default=1e-6)
    parser.add_argument("--norm", type=float, default=0.01)
    parser.add_argument("--key-gain", type=float, help="Key gain cutoff, defaults to --gain")
    parser.add_argument("--key-norm", type=float, help="Key row norm cutoff, defaults to --norm")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--rms-repair", choices=("sketch", "retain", "diagonal"), default="sketch")
    parser.add_argument("--seed", type=int, default=20261218)
    export(parser.parse_args())
