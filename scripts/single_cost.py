"""Replay zero-data S-line construction to separate compute from export cost.

Synchronize each operation to measure its duration, then check it against the
original student mappings. No text, calibration or validation data is loaded.
"""

from pathlib import Path
import json

import torch

from drydistill.single import candidates, folding, lila_split, rewrite, score_edges, selection
from drydistill.single_export import clock
from drydistill.single_probe import arguments, dump, load, projections


@torch.inference_mode()
def replay(args):
    cfg = json.loads(args.config.read_text())
    width = cfg["main_width"]
    start = clock(args.device)
    net, _ = load("qwen", cfg, args.device)
    load_seconds = clock(args.device) - start
    manifests = {}
    for tag in ("weight_weight", "lila", "fold"):
        p = args.artifacts / f"{width}_{tag}" / "mapping.json"
        info = json.loads(p.read_text())
        assert info["config"] == cfg
        manifests[tag] = info
    by_layer = {}
    for index, layer in enumerate(net.model.layers):
        g, u, d, gain = projections(layer, True)
        seed = cfg["seed"] + index
        times = by_layer[index + 1] = {}

        def measure(label, fn):
            t = clock(args.device)
            value = fn()
            times[label] = clock(args.device) - t
            return value

        src, dst = measure(
            "candidate_search", lambda: candidates(g, u, seed, cfg["near"], cfg["random"])
        )
        edges = measure(
            "quadrature_and_scoring", lambda: score_edges(g, u, d, src, dst, gain, order=cfg["order"])
        )
        plan = measure(
            "disjoint_selection",
            lambda: selection(g, u, d, edges, width, seed=seed, gain=gain, order=cfg["order"]),
        )
        reduced = measure("rewrite", lambda: rewrite(g, u, d, plan))
        assert all(torch.isfinite(x).all() for x in reduced)
        assert manifests["weight_weight"]["layers_zero_based"][str(index)] == plan.export()

        lila = cfg["lila"]
        score = measure(
            "lila_factorization", lambda: lila_split(u, lila["rank"], lila["iterations"], seed)
        )
        keep = score.topk(width).indices.sort().values
        assert manifests["lila"]["layers_zero_based"][str(index)]["keep"] == keep.tolist()
        *_, labels = measure("folding", lambda: folding(g, u, d, width, seed, cfg["fold_iterations"]))
        assert manifests["fold"]["layers_zero_based"][str(index)]["clusters"] == labels.tolist()

    summary = {
        "layers": len(by_layer),
        "load_seconds": load_seconds,
        "width": width,
        "tokens": 0,
        "teacher_forwards": 0,
        "backward_steps": 0,
        "replay_mappings_equal": True,
        "device": str(args.device),
        "seconds_per_layer": by_layer,
        "total_seconds_by_operation": {k: sum(v[k] for v in by_layer.values()) for k in by_layer[1]},
        "original_export_and_hash_seconds": {
            k: v["seconds_export_and_hash"] for k, v in manifests.items()
        },
        "candidate_pairs": sum(len(layer.mlp.gate_proj.weight) for layer in net.model.layers)
        * (cfg["near"] + cfg["random"]),
    }
    if torch.device(args.device).type == "cuda":
        summary["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(args.device)
        summary["gpu"] = torch.cuda.get_device_name(args.device)
    dump(args.results / "cost-replay.json", summary)
    print({k: v for k, v in summary.items() if k != "seconds_per_layer"})


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/s"))
    replay(parser.parse_args())
