"""Compare Q/K row energies and operator errors on the pinned OLMo 3 32B first layer."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3Attention, Olmo3RotaryEmbedding

from drydistill.query_compact import CompactProjection, query_mask, query_weights
from scripts.probe_olmo32b_qk_layer import PREFIX, score_error, scores


class VerifiedCache:
    def __init__(self, source, archive_path, cache):
        self.cache = cache
        self.archive = json.loads(archive_path.read_text())
        self.ranges = self.archive["ranges"]
        self.ranges_by_name = {
            key.split(":")[0]: key for key in self.ranges if not key.startswith("model.embed_tokens.")
        }
        index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
        if any(index[key.split(":")[0]] != row["shard"] for key, row in self.ranges.items()):
            raise ValueError("Source index differs from the archived device probes")
        manifest = json.loads((source / "source.json").read_text())
        if (manifest["repo"], manifest["revision"]) != (self.archive["repository"], self.archive["revision"]):
            raise ValueError("Source revision differs from the archived device probes")

    def fetch(self, key, shape):
        name, byte_range = key.split(":")
        start, end = (int(i) for i in byte_range.split("-"))
        payload = bytearray((self.cache / f"{name}.{start}-{end + 1}.bin").read_bytes())
        if hashlib.sha256(payload).hexdigest() != self.ranges[key]["sha256"]:
            raise ValueError(f"Cached bytes differ from the pinned original range {key}")
        return torch.frombuffer(payload, dtype=torch.bfloat16).reshape(shape)

    def tensor(self, key, shape):
        return self.fetch(self.ranges_by_name[key], shape)

    def hidden(self, width):
        ranges = {
            int(key.split(":")[1].split("-")[0]): key
            for key in self.ranges
            if key.startswith("model.embed_tokens.")
        }
        embeddings = {}
        unique = sorted({token for prefix in self.archive["input_token_ids"] for token in prefix})
        start = min(ranges) - unique[0] * width * 2
        for token in unique:
            embeddings[token] = self.fetch(ranges[start + token * width * 2], (width,))
        return torch.stack(
            [
                torch.stack([embeddings[token] for token in prefix])
                for prefix in self.archive["input_token_ids"]
            ]
        )


@torch.inference_mode()
def run(args):
    archive = VerifiedCache(args.source, args.archived_probe, args.cache)
    cfg = AutoConfig.from_pretrained(args.source, local_files_only=True)
    attention = Olmo3Attention(cfg, layer_idx=0)
    if cfg.layer_types[0] != "sliding_attention":
        raise ValueError("Expected the first native layer to use sliding-window RoPE")
    cfg.rope_parameters = {"rope_type": "default", "rope_theta": cfg.rope_parameters["rope_theta"]}
    rotary = Olmo3RotaryEmbedding(cfg)
    projection = {side: getattr(attention, f"{side}_proj") for side in ("q", "k")}
    gain = {}
    for side, p in projection.items():
        p.weight = torch.nn.Parameter(
            archive.tensor(f"{PREFIX}{side}_proj.weight", p.weight.shape), requires_grad=False
        )
        target = getattr(attention, f"{side}_norm")
        gain[side] = archive.tensor(f"{PREFIX}{side}_norm.weight", target.weight.shape)
        target.weight.copy_(gain[side])
    x = archive.hidden(cfg.hidden_size)
    reference = scores(attention, rotary, x)
    result = {
        "parent_probe": args.archived_probe.name,
        "parent_probe_sha256": hashlib.sha256(args.archived_probe.read_bytes()).hexdigest(),
        "revision": archive.archive["revision"],
        "layer": 1,
        "prefixes": len(x),
        "causal_scores": archive.archive["compared_causal_scores"],
        "comparisons": {},
    }
    for kind in ("gain", "magnitude", "gain_times_magnitude"):
        record = {}
        masks = {}
        for side, p in projection.items():
            mask, norms = query_mask(p.weight, gain[side], kind, 1e-6, float("inf"))
            if kind == "gain_times_magnitude":
                keep_order = torch.argsort(norms * gain[side].abs().float(), stable=True)
                count = int(mask.sum())
                mask = torch.zeros_like(mask)
                mask[keep_order[:count]] = True
            masks[side] = mask
            unweighted_energy = norms.square()
            weighted_energy = (norms * gain[side].float()).square()
            record[side] = {
                "selected_rows": int(mask.sum()),
                "projection_rows": len(mask),
                "deleted_ordinary_energy_share": float(
                    unweighted_energy[mask].sum() / unweighted_energy.sum()
                ),
                "deleted_gain_weighted_energy_share": float(
                    weighted_energy[mask].sum() / weighted_energy.sum()
                ),
                "max_abs_removed_gain": float(gain[side][mask].abs().max()),
            }
            setattr(attention, f"{side}_proj", p)
            getattr(attention, f"{side}_norm").weight.copy_(gain[side].masked_fill(mask, 0))
        record["exact_dense_denominator"] = score_error(reference, scores(attention, rotary, x))
        ranks = [(0, 0), (16, 16)]
        if kind == "gain":
            ranks.extend(((16, 0), (0, 16)))
        for q_rank, k_rank in ranks:
            for (side, p), rank in zip(projection.items(), (q_rank, k_rank), strict=True):
                weight, masked_gain, keep = query_weights(
                    p.weight, gain[side], masks[side], rank, seed=20261218
                )
                compact = CompactProjection(
                    p.in_features, p.out_features, keep.tolist(), rank, dtype=p.weight.dtype
                )
                compact.weight.copy_(weight)
                setattr(attention, f"{side}_proj", compact)
                getattr(attention, f"{side}_norm").weight.copy_(masked_gain)
                if rank:
                    removed = p.weight[masks[side]].float().square().sum()
                    repaired = weight[len(keep) :].float().square().sum()
                    record[side]["rank16_sketch_energy_share"] = float(repaired / removed)
                    record[side]["projection_parameters_removed"] = p.weight.numel() - weight.numel()
            record[f"q_rank_{q_rank}_k_rank_{k_rank}"] = score_error(reference, scores(attention, rotary, x))
        result["comparisons"][kind] = record
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare matched Q/K row masks on the verified 32B first layer"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--archived-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
