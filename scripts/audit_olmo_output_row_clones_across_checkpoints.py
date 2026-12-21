"""Describe near-copied BF16 output rows across related 7B checkpoints."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import audit_olmo32b_shared_output_geometry as geometry


trial = geometry.trial
CHECKPOINTS = {label: Path("data/models") / model for label, model in (
    ("base7b", "olmo-base"), ("code31_7b", "olmo-code31"), ("math31_7b", "olmo-math31"))}
OUT = trial.REPORT / "cross_scale_row_geometry.json"


def clusters(pairs):
    components = {}
    def search(x):
        while components[x] != x:
            x = components[x]
        return x
    for a, b in pairs:
        components.setdefault(a, a)
        components.setdefault(b, b)
        components[search(a)] = search(b)
    by_component = defaultdict(list)
    for token in components:
        by_component[search(token)].append(token)
    return sorted((sorted(group) for group in by_component.values()), key=lambda g: (-len(g), g))


def inspect(checkpoint, common, tokenizer_32b):
    index_path = checkpoint / trial.first.INDEX
    tokenizer = checkpoint / "tokenizer.json"
    source = checkpoint / "source.json"
    index = trial.base.read(index_path)
    token = trial.base.read(tokenizer)["model"]
    tokens = {i: mark for mark, i in token["vocab"].items()}
    base_tokens = {i: mark for mark, i in tokenizer_32b["vocab"].items()}
    shard = checkpoint / index["weight_map"][trial.KEY]
    with safe_open(shard, framework="pt", device="cpu") as handle:
        w = handle.get_tensor(trial.KEY)
        if w.dtype != torch.bfloat16 or w.ndim != 2:
            raise ValueError("Expected a native output head")
        raw = w.view(torch.int16).numpy()
        width = raw.shape[1]
        edges = set()
        offsets = list(range(0, width - 15, 257))
        for offset in offsets:
            signatures = np.ascontiguousarray(raw[:, offset:offset + 16]).view("V32").ravel()
            _, inv, counts = np.unique(signatures, return_inverse=True, return_counts=True)
            for group in np.flatnonzero(counts > 1):
                rows = np.flatnonzero(inv == group).tolist()
                edges.update((a, b) for j, a in enumerate(rows) for b in rows[j + 1:])
        distance = {(a, b): int(np.count_nonzero(raw[a] != raw[b])) for a, b in edges}
        nearby = {edge: d for edge, d in distance.items() if d <= 64}
        relevant = {edge: d for edge, d in nearby.items() if all(i in common for i in edge)}
    return {
        "source": str(checkpoint), "source_sha256": {str(p): trial.shared.sha256(p) for p in (source, index_path, tokenizer, shard)},
        "shape": list(raw.shape), "positions": offsets, "exact_prefix_candidates": len(edges),
        "pairs_with_at_most_64_differences": len(nearby),
        "candidate_connected_groups": clusters(nearby),
        "pairs_with_at_most_64_differences_in_32b_group": len(relevant),
        "candidate_pair_disagreement_range": [min(nearby.values()), max(nearby.values())] if nearby else None,
        "same_BPE_merges": token["merges"] == tokenizer_32b["merges"],
        "changed_vocabulary_labels": {i: [base_tokens.get(i), tokens.get(i)]
                                      for i in sorted(set(tokens) | set(base_tokens)) if tokens.get(i) != base_tokens.get(i)},
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    common = {r["id"] for r in trial.base.read(trial.REPORT / "row_geometry.json")["rows"]}
    tokenizer_path = trial.PARENT / "tokenizer.json"
    tokenizer_32b = trial.base.read(tokenizer_path)["model"]
    result = {}
    for label, model in CHECKPOINTS.items():
        result[label] = inspect(model, common, tokenizer_32b)
        print(label, result[label]["pairs_with_at_most_64_differences"],
              result[label]["pairs_with_at_most_64_differences_in_32b_group"], flush=True)
    trial.shared.save(OUT, {"source_sha256": {str(Path(__file__)): trial.shared.sha256(Path(__file__)),
                         str(trial.REPORT / "row_geometry.json"): trial.shared.sha256(trial.REPORT / "row_geometry.json"),
                         str(tokenizer_path): trial.shared.sha256(tokenizer_path)},
                         "width_per_prefilter": 16, "32b_token_ids": sorted(common), "models": result,
                         "scope": "Exact-prefix candidates at fixed offsets, then full-tensor Hamming distance; "
                                  "groups are pair components, not an exhaustive near-neighbor search."})
