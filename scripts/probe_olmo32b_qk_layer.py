"""Measure rank-16 Q/K compaction on OLMo 3 32B layer 1 from exact source ranges."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3Attention, Olmo3RotaryEmbedding, apply_rotary_pos_emb, repeat_kv

from drydistill.eval_data import sha256
from drydistill.query_compact import CompactProjection, query_weights
from drydistill.single_probe import dump
from reports.query_compact.recompute_rope_planes import BASE_32B_REPO, BASE_32B_REVISION, read_range


PREFIX = "model.layers.0.self_attn."


class OfficialRanges:
    def __init__(self, source, cache):
        manifest = json.loads((source / "source.json").read_text())
        if (manifest["repo"], manifest["revision"]) != (BASE_32B_REPO, BASE_32B_REVISION):
            raise ValueError("Probe source must be the pinned OLMo 3 32B release")
        self.cache = cache
        self.map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}
        self.base = f"https://huggingface.co/{BASE_32B_REPO}/resolve/{BASE_32B_REVISION}"
        self.evidence = {}

    def shard(self, name):
        shard = self.map[name]
        if shard not in self.headers:
            url = f"{self.base}/{shard}"
            raw = read_range(url, 0, 65535)
            header_size = int.from_bytes(raw[:8], "little")
            if header_size + 8 > len(raw):
                raw = read_range(url, 0, header_size + 7)
            self.headers[shard] = (url, header_size + 8, json.loads(raw[8:8 + header_size]))
        url, start, header = self.headers[shard]
        return shard, url, start, header[name]

    def fetch(self, name, rows=None):
        shard, url, header_size, entry = self.shard(name)
        start, stop = entry["data_offsets"]
        if entry["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 source tensor {name}")
        shape = entry["shape"]
        if rows is not None:
            first, last = rows
            if not 0 <= first < last <= shape[0]:
                raise ValueError(f"Invalid slice for {name}")
            row_bytes = 2 * shape[1]
            stop = start + last * row_bytes
            start += first * row_bytes
            shape = [last - first, shape[1]]
        start, stop = header_size + start, header_size + stop
        cached = self.cache / f"{name}.{start}-{stop}.bin"
        if not cached.is_file():
            size = 4 * 1024 * 1024
            ranges = [(left, min(left + size, stop) - 1) for left in range(start, stop, size)]
            with ThreadPoolExecutor(max_workers=12) as pool:
                parts = list(pool.map(lambda part: read_range(url, *part), ranges))
            temporary = cached.with_suffix(".pending")
            temporary.write_bytes(b"".join(parts))
            temporary.replace(cached)
        data = bytearray(cached.read_bytes())
        self.evidence[f"{name}:{start}-{stop - 1}"] = {"shard": shard, "sha256": hashlib.sha256(data).hexdigest()}
        return torch.frombuffer(data, dtype=torch.bfloat16).reshape(shape)


def load_inputs(args, cfg, reader):
    task = "wiki_pg19_validation"
    manifest = json.loads((args.data / "manifest.json").read_text())[task]
    payload = args.data / f"{task}.jsonl"
    if sha256(payload) != manifest["sha256"]:
        raise ValueError("PG-19 development corpus changed")
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    docs = [json.loads(row) for row in payload.read_text().splitlines()[:4]]
    all_ids = [tokenizer.encode(doc["text"], add_special_tokens=False).ids[:16] for doc in docs]
    unique = sorted({tid for ids in all_ids for tid in ids})
    if max(unique) >= cfg.vocab_size or any(len(ids) != 16 for ids in all_ids):
        raise ValueError("Invalid fixed PG-19 prefixes")
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(lambda i: reader.fetch("model.embed_tokens.weight", (i, i + 1)), unique))
    embeddings = torch.cat(rows)
    lookup = {i: row for row, i in enumerate(unique)}
    ids = torch.tensor([[lookup[i] for i in prefix] for prefix in all_ids])
    return embeddings[ids].to(args.device), manifest, [doc["id"] for doc in docs], all_ids


def scores(attn, rotary, hidden):
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(hidden)).view(shape).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden)).view(shape).transpose(1, 2)
    positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
    q, k = apply_rotary_pos_emb(q, k, *rotary(hidden, positions))
    k = repeat_kv(k, attn.num_key_value_groups)
    return (q.float() @ k.float().transpose(-1, -2)) * attn.scaling


def score_error(reference, actual):
    causal = torch.ones_like(reference[0, 0], dtype=torch.bool).tril()
    reference, actual = reference[..., causal], actual[..., causal]
    err = (actual - reference).abs()
    return {
        "compared_causal_scores": err.numel(),
        "teacher_score_abs_mean": float(reference.abs().mean()),
        "absolute_error_mean": float(err.mean()),
        "absolute_error_p95": float(err.flatten().quantile(0.95)),
        "absolute_error_max": float(err.max()),
        "relative_score_rmse": float((err.square().mean() / reference.square().mean()).sqrt()),
    }


@torch.inference_mode()
def run(args):
    cfg = AutoConfig.from_pretrained(args.source, local_files_only=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    reader = OfficialRanges(args.source, args.cache)
    attention = Olmo3Attention(cfg, layer_idx=0)
    layer_cfg = deepcopy(cfg)
    if args.rope_policy == "per-layer" and cfg.layer_types[0] == "sliding_attention":
        theta = cfg.rope_parameters["rope_theta"]
        layer_cfg.rope_parameters = {"rope_type": "default", "rope_theta": theta}
    rotary = Olmo3RotaryEmbedding(layer_cfg).to(args.device)
    for name in ("q", "k"):
        for suffix in ("proj", "norm"):
            tensor = reader.fetch(f"{PREFIX}{name}_{suffix}.weight")
            getattr(attention, f"{name}_{suffix}").weight = torch.nn.Parameter(tensor.to(args.device), requires_grad=False)
    hidden, corpus, docs, ids = load_inputs(args, cfg, reader)
    reference = scores(attention, rotary, hidden)
    projections = {name: getattr(attention, f"{name}_proj") for name in ("q", "k")}
    gains = {name: getattr(attention, f"{name}_norm").weight.clone() for name in projections}
    removed = {name: gain.float().abs() < 1e-6 for name, gain in gains.items()}
    for name in ("q", "k"):
        getattr(attention, f"{name}_norm").weight.copy_(gains[name].masked_fill(removed[name], 0))
    exact_denominator = score_error(reference, scores(attention, rotary, hidden))

    def apply_compact(available_rank):
        records = {}
        for name, projection in projections.items():
            remove = removed[name]
            rank = min(available_rank, int(remove.sum()) - 1, projection.in_features)
            weight, gain, keep = query_weights(projection.weight, gains[name], remove, rank, seed=20261218)
            compact = CompactProjection(projection.in_features, projection.out_features, keep.tolist(), rank,
                                        device=args.device, dtype=weight.dtype).to(args.device)
            compact.weight.copy_(weight)
            getattr(attention, f"{name}_norm").weight.copy_(gain)
            setattr(attention, f"{name}_proj", compact)
            records[name] = {"removed_rows": int(remove.sum()), "rank": rank,
                             "projection_parameters_removed": projection.weight.numel() - weight.numel(),
                             "deleted_weight_energy": float(projection.weight[remove].float().square().sum()),
                             "rms_sketch_energy": float(weight[keep.numel():].float().square().sum())}
        return records

    apply_compact(0)
    without_denominator_repair = score_error(reference, scores(attention, rotary, hidden))
    records = apply_compact(16)
    actual = scores(attention, rotary, hidden)
    body = {
        "repository": BASE_32B_REPO, "revision": BASE_32B_REVISION,
        "corpus": corpus["sha256"], "documents": docs, "input_token_ids": ids,
        "layer": 1, "query_heads": cfg.num_attention_heads, "kv_heads": cfg.num_key_value_heads,
        "head_dim": attention.head_dim, "projection_precision": "bfloat16",
        "rope_policy": args.rope_policy, "rope_type": rotary.rope_type,
        "attention_scaling": rotary.attention_scaling,
        "rotary_frequencies": str(rotary.inv_freq.dtype), "score_accumulation": "float32",
        "method": "gain cutoff 1e-6 with separate 16-row Q and K denominator sketches",
        "ranges": reader.evidence, "mapping": records,
        **score_error(reference, actual),
        "layer_only_controls": {
            "zero_gains_exact_dense_denominator": exact_denominator,
            "zero_gains_compact_no_denominator_repair": without_denominator_repair,
        },
    }
    dump(args.output, body)
    print(json.dumps({key: body[key] for key in ("layer", "mapping", "compared_causal_scores",
                                                 "absolute_error_mean", "relative_score_rmse")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pg19"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rope-policy", choices=("per-layer", "shared-yarn"), default="per-layer")
    run(parser.parse_args())
