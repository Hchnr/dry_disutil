"""Measure low-gain RoPE planes from fixed OLMo 3 weights without inference."""

import argparse
import csv
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from safetensors import safe_open
from safetensors.torch import save_file

GAIN_CUTOFF = 1e-6
GAIN_SWEEP = (1e-10, 1e-9, 1e-8, 1e-7, GAIN_CUTOFF, 1e-5, 1e-4, 1e-3, 1e-2)
BASE_REPO = "allenai/Olmo-3-1025-7B"
BASE_32B_REPO = "allenai/Olmo-3-1125-32B"
STAGES = {
    "stage1-step0": "f129a5d178fd784d802a521d6f388c6df6988fd6",
    "stage1-step1000": "d82e70ec28daa79d25405cd128e127c52bb10516",
    "stage1-step10000": "7717822de388435b332d8c4a7ab7d88412fff939",
    "stage1-step100000": "1d074dbc15d91544abe47d5508ac1670ef8c7129",
    "stage1-step500000": "b7ca880aa2ec6c312d15bebc9a389df83be31150",
    "stage1-step1000000": "cb286dcdaaf3f92b3c419dd77439078fdebffe53",
    "stage1-step1400000": "52bde0bfed7e329f31a80460320b6c622ad28571",
    "stage2-step1000": "2079c9080d94a23d90601169ab4d44c44797fe8f",
    "stage3-step1000": "446ae231fa094d6e0c04aefc9893d2a4799183ff",
}
BASE_32B_REVISION = "c2b61dae89a1ad10e4ad5653d0e46b590902607b"
LOCAL_7B = (
    ("olmo-base", BASE_REPO, "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
    ("olmo-math", "allenai/Olmo-3-7B-RL-Zero-Math", "dee26a4074b88215cd1326472e1ab14d0259d892"),
    ("olmo-code", "allenai/Olmo-3-7B-RL-Zero-Code", "a961af69d75f9c52b3ae4db7b1664d890229b7ca"),
    ("olmo-if", "allenai/Olmo-3-7B-RL-Zero-IF", "3cae007c5324a9a06ee6780f03b848bc7b8fd440"),
)


def get_json(url):
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    return response.json()


def read_range(url, start, stop):
    for attempt in range(4):
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{stop}"}, timeout=20, stream=True) as response:
                expected = rf"bytes {start}-{stop}/\d+"
                actual = response.headers.get("content-range", "")
                if response.status_code != 206 or not re.fullmatch(expected, actual):
                    raise ValueError(f"Unexpected range response {response.status_code} for {url}: {actual}")
                data = response.content
                if len(data) != stop - start + 1:
                    raise ValueError(f"Incomplete range for {url}")
                return data
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def model_shape(config):
    q_heads = config["num_attention_heads"]
    dim = config.get("head_dim") or config["hidden_size"] // q_heads
    return config["num_hidden_layers"], q_heads, config["num_key_value_heads"], dim


def gain_names(layers):
    return [f"model.layers.{layer}.self_attn.{role}_norm.weight" for layer in range(layers) for role in ("q", "k")]


def fetch_gains(repo, revision, expected_shape, single_shard=False):
    base = f"https://huggingface.co/{repo}/resolve/{revision}"
    if model_shape(get_json(f"{base}/config.json")) != expected_shape:
        raise ValueError(f"Unexpected attention shape for {repo} at {revision}")
    names = gain_names(expected_shape[0])
    if single_shard:
        weight_map = dict.fromkeys(names, "model.safetensors")
    else:
        weight_map = get_json(f"{base}/model.safetensors.index.json")["weight_map"]
    headers = {}
    for shard in sorted({weight_map[name] for name in names}):
        url = f"{base}/{shard}"
        data = read_range(url, 0, 65535)
        header_size = int.from_bytes(data[:8], "little")
        if header_size + 8 > len(data):
            data = read_range(url, 0, header_size + 7)
        headers[shard] = (url, header_size + 8, json.loads(data[8:header_size + 8]))

    def read_weight(name):
        url, offset, header = headers[weight_map[name]]
        record = header[name]
        start, stop = record["data_offsets"]
        raw = read_range(url, offset + start, offset + stop - 1)
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[record["dtype"]]
        return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(record["shape"])

    with ThreadPoolExecutor(max_workers=12) as pool:
        return dict(zip(names, pool.map(read_weight, names), strict=True))


def load_weights(path, names, repo, revision):
    source = json.loads((path / "source.json").read_text())
    if (source["repo"], source["revision"]) != (repo, revision):
        raise ValueError(f"Unexpected snapshot in {path}")
    weights = {}
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    for shard in sorted({weight_map[name] for name in names}):
        with safe_open(path / shard, framework="pt", device="cpu") as handle:
            weights.update({name: handle.get_tensor(name) for name in names if weight_map[name] == shard})
    return weights


def cached_gains(cache, repo, revision, shape, single_shard=False):
    if not cache.is_file():
        gains = fetch_gains(repo, revision, shape, single_shard)
        save_file(gains, cache, metadata={"repo": repo, "revision": revision})
        return gains
    with safe_open(cache, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
        if (metadata["repo"], metadata["revision"]) != (repo, revision):
            raise ValueError(f"Wrong checkpoint in {cache}")
        names = gain_names(shape[0])
        if set(names) != set(handle.keys()):
            raise ValueError(f"Incomplete gains in {cache}")
        return {name: handle.get_tensor(name) for name in names}


def gains_digest(weights):
    digest = hashlib.sha256()
    for name, weight in sorted(weights.items()):
        digest.update(f"{name}:{weight.dtype}:{tuple(weight.shape)}\n".encode())
        digest.update(weight.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def analyze(weights, shape, reference, cutoff=GAIN_CUTOFF):
    layers, q_heads, k_heads, dim = shape
    groups = q_heads // k_heads
    rows, masks = [], []
    for layer in range(layers):
        prefix = f"model.layers.{layer}.self_attn."
        q = (weights[prefix + "q_norm.weight"].float().abs() < cutoff).reshape(q_heads, dim)
        k = (weights[prefix + "k_norm.weight"].float().abs() < cutoff).reshape(k_heads, dim)
        qa, qb = q.chunk(2, dim=1)
        ka, kb = k.chunk(2, dim=1)
        q_pairs, k_pairs = qa & qb, ka & kb
        joint = k_pairs & q_pairs.reshape(k_heads, groups, dim // 2).all(1)
        repeated_k_pairs = k_pairs.repeat_interleave(groups, dim=0)
        expected_expanded = (q_pairs.sum(1) * repeated_k_pairs.sum(1)).sum() / (dim // 2)
        masks.append(joint)
        original = reference[layer] if reference is not None else torch.zeros_like(joint)
        rows.append(
            {
                "layer": layer + 1,
                "q_coordinates": q.numel(),
                "k_coordinates": k.numel(),
                "q_low_gain_coordinates": int(q.sum()),
                "k_low_gain_coordinates": int(k.sum()),
                "q_low_gain_planes": int(q_pairs.sum()),
                "k_low_gain_planes": int(k_pairs.sum()),
                "joint_planes_common_to_group": int(joint.sum()),
                "joint_planes_after_gqa_expansion": int((q_pairs & repeated_k_pairs).sum()),
                "expected_expanded_joint_planes_within_head": float(expected_expanded),
                "joint_intersection_vs_7b_final": int((joint & original).sum()) if reference is not None else None,
                "joint_union_vs_7b_final": int((joint | original).sum()) if reference is not None else None,
            }
        )
    return masks, rows


def threshold_sweep(name, weights, shape):
    layers, q_heads, k_heads, dim = shape
    keys = (
        "q_low_gain_planes",
        "k_low_gain_planes",
        "joint_planes_common_to_group",
        "joint_planes_after_gqa_expansion",
        "expected_expanded_joint_planes_within_head",
    )
    for cutoff in GAIN_SWEEP:
        _, rows = analyze(weights, shape, None, cutoff)
        yield {
            "checkpoint": name,
            "cutoff": cutoff,
            "q_planes": layers * q_heads * (dim // 2),
            "k_planes": layers * k_heads * (dim // 2),
            **{key: sum(row[key] for row in rows) for key in keys},
        }


def frequency_bands(name, masks, cutoff):
    first_plane = 0
    for band in torch.stack(masks).tensor_split(4, dim=-1):
        stop_plane = first_plane + band.shape[-1]
        yield {
            "checkpoint": name,
            "cutoff": cutoff,
            "first_plane": first_plane,
            "last_plane": stop_plane - 1,
            "group_plane_count": band.numel(),
            "joint_low_gain_count": int(band.sum()),
        }
        first_plane = stop_plane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--gains-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.gains_cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    shape_7b = (32, 32, 32, 128)
    shape_32b = (64, 40, 8, 128)
    final_weights = load_weights(args.models_dir / "olmo-base", gain_names(32), *LOCAL_7B[0][1:])
    final_mask, _ = analyze(final_weights, shape_7b, None)
    records, sources, thresholds, bands = [], {}, [], []
    work = [(name, BASE_REPO, rev, shape_7b, False) for name, rev in STAGES.items()]
    work.extend((name, repo, rev, shape_7b, True) for name, repo, rev in LOCAL_7B)
    work.append(("olmo-32b-base", BASE_32B_REPO, BASE_32B_REVISION, shape_32b, False))
    for name, repo, revision, shape, local in work:
        if local:
            weights = load_weights(args.models_dir / name, gain_names(shape[0]), repo, revision)
        else:
            weights = cached_gains(args.gains_cache / f"{name}.safetensors", repo, revision, shape)
        masks, rows = analyze(weights, shape, final_mask if shape == shape_7b else None)
        bands.extend(frequency_bands(name, masks, GAIN_CUTOFF))
        if name in {"olmo-base", "olmo-32b-base"}:
            thresholds.extend(threshold_sweep(name, weights, shape))
            strict_masks, _ = analyze(weights, shape, None, cutoff=1e-8)
            bands.extend(frequency_bands(name, strict_masks, 1e-8))
        records.extend({"checkpoint": name, **row} for row in rows)
        summary = {
            key: sum(row[key] for row in rows)
            for key, value in rows[0].items()
            if key != "layer" and value is not None
        }
        sources[name] = {
            "repo": repo,
            "revision": revision,
            "source": f"https://huggingface.co/{repo}/tree/{revision}",
            "gain_tensor_sha256": gains_digest(weights),
            "layers": shape[0],
            "query_heads": shape[1],
            "key_value_heads": shape[2],
            "head_dim": shape[3],
            "summary": summary,
        }
        print(name, summary["joint_planes_common_to_group"], flush=True)

    for filename, rows in (
        ("rope_plane_layers.csv", records),
        ("rope_gain_thresholds.csv", thresholds),
        ("rope_plane_frequency_bands.csv", bands),
    ):
        with (args.output / filename).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "rope_plane_sources.json").write_text(
        json.dumps({"gain_cutoff": GAIN_CUTOFF, "checkpoints": sources}, indent=2) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
