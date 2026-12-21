"""Matched-budget LayerTrim allocation and SwiGLU channel scoring."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from drydistill.prefix_compress import EXTRA_MODELS, energy_keep, strata
from drydistill.single_export import Student, clock, common_state
from drydistill.single_probe import capture, dump, inputs, load, projections


def even_aligned_widths(layer_count, width, target, selected, alignment):
    dropped = (width - target) * layer_count
    if dropped % alignment:
        raise ValueError("Total compression is not divisible by alignment")
    quotient, remainder = divmod(dropped // alignment, len(selected))
    sizes = [width] * layer_count
    for rank, i in enumerate(selected):
        sizes[i] -= alignment * (quotient + (rank < remainder))
    if min(sizes) <= 0 or sum(sizes) != layer_count * target:
        raise ValueError("Cannot realize block-influence budget with selected layers")
    return sizes


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    cfg = json.loads(Path("configs/single.json").read_text())
    source = Path(EXTRA_MODELS.get(args.model, cfg["models"]["qwen"]["path"]))
    cfg["models"][args.model] = {"path": str(source)}
    net, tok = load(args.model, cfg, args.device)
    size = net.config.intermediate_size
    depth = len(net.model.layers)
    removed = 3 * net.config.hidden_size * (size - args.width) * depth
    parameters_per_layer = sum(p.numel() for p in net.model.layers[0].parameters())
    equivalent = removed / parameters_per_layer
    selected_count = args.layers if args.layers is not None else math.ceil(2 * equivalent)
    if not 0 < args.width < size or not 0 < selected_count <= depth or args.alignment <= 0:
        raise ValueError("Expected strictly reduced positive width and enough selected layers")
    cal, _ = inputs(cfg, tok, "train", args.device)
    cal = cal[:4]
    values = {}

    def bind(i):
        def hook(_module, argv, kw, y):
            x = argv[0] if argv else kw["hidden_states"]
            values[i] = 1 - F.cosine_similarity(x.float(), y.float(), dim=-1).mean().item()

        return hook

    start = clock(args.device)
    handles = [
        layer.register_forward_hook(bind(i), with_kwargs=True) for i, layer in enumerate(net.model.layers)
    ]
    try:
        activations = capture(net, list(range(depth)), cal, 4)
    finally:
        for h in handles:
            h.remove()
    ordered = sorted(range(depth), key=lambda i: (values[i], i))[:selected_count]
    widths = even_aligned_widths(depth, size, args.width, ordered, args.alignment)
    cfg["block_influence"] = {
        "paper": "https://arxiv.org/abs/2610.19121",
        "selected_layers": [i + 1 for i in ordered],
        "alignment": args.alignment,
        "layer_equivalent": equivalent,
        "rule": "ceil(2 * layer_equivalent), same public corpus budget, exact width sum",
    }
    name = f"{args.model}_{args.width}_layertrim_bi{selected_count}"
    built = Student(name, widths, 4)
    meta = {
        "seconds": clock(args.device) - start,
        "batches": 1,
        "sha256": hashlib.sha256(cal.cpu().numpy().tobytes()).hexdigest(),
    }
    for i, layer in enumerate(net.model.layers):
        g, u, d, _ = projections(layer, True)
        t = clock(args.device)
        if widths[i] == size:
            keep = torch.arange(size, device=args.device)
        else:
            h = activations[i].to(args.device, dtype=torch.float64)
            prefix, body = strata(h, cfg["sequence_length"])
            keep = energy_keep(prefix, body, d, widths[i], "all")
        built.add(
            i,
            (g[keep], u[keep], d[:, keep]),
            {
                "keep": keep.tolist(),
                "block_influence": values[i],
                "width": widths[i],
            },
            t,
        )
    record = built.save(args.output, common_state(net), cfg, source, meta)
    dump(
        args.results / f"{name}.json",
        {
            "build": record,
            "widths": widths,
            "block_influence": values,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/block_influence"))
    parser.add_argument("--results", type=Path, default=Path("results/block_influence"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--model", choices=("qwen", *EXTRA_MODELS), default="qwen")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--layers", type=int, help="Override the number of layers to trim")
    parser.add_argument("--alignment", type=int, default=128)
    run(parser.parse_args())
