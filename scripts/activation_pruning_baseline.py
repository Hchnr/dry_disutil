"""Export FFN activation-energy pruning controls at a fixed dense width."""

import argparse
import hashlib
import math
from pathlib import Path

import torch

from drydistill.eval_data import wiki_segments
from drydistill.single import ridge_down
from drydistill.single_export import Student, clock, common_state, keep_only
from drydistill.single_probe import capture, dump, gram, load, projections


def activation_keep(activations, down, width):
    """Rank channels by their mean squared isolated contribution to the residual."""
    score = activations.float().square().mean(0) * down.float().square().sum(0)
    return score.argsort(descending=True, stable=True)[:width].sort().values


@torch.inference_mode()
def export(args):
    source = args.teacher
    cfg = {
        "models": {"teacher": {"path": str(source)}},
        "sequence_length": args.length,
        "selection": "mean_squared_activation_x_squared_down_column_norm",
        "data_root": str(args.data),
        "calibration_split": "train",
        "segment_seed": args.seed,
        "ridge_relative": args.ridge,
    }
    net, tok = load("teacher", cfg, args.device)
    if not (0 < args.width < net.config.intermediate_size and args.ridge > 0 and args.batch > 0):
        raise ValueError("require reduced FFN width, positive ridge and positive batch size")
    segments = wiki_segments(
        tok, split="train", count=args.documents, length=args.length, seed=args.seed, root=args.data
    )
    ids = torch.tensor(segments, device=args.device, dtype=torch.long)
    start = clock(args.device)
    h_teacher = capture(net, list(range(len(net.model.layers))), ids, args.batch)
    calibration = {
        "seconds": clock(args.device) - start,
        "batches": math.ceil(len(ids) / args.batch),
        "sha256": hashlib.sha256(ids.cpu().numpy().astype("<i8").tobytes()).hexdigest(),
    }
    prefix = f"{args.width}_activation_energy{args.documents}"
    pruned = Student(prefix, args.width, args.documents)
    repaired = Student(prefix + "_ridge", args.width, args.documents)
    for index, layer in enumerate(net.model.layers):
        start = clock(args.device)
        gate, up, down, _ = projections(layer, False)
        h = h_teacher.pop(index).to(device=args.device)
        keep = activation_keep(h, down, args.width)
        info = {"keep": keep.tolist()}
        shared_seconds = clock(args.device) - start
        start = clock(args.device)
        reduced = keep_only(gate, up, down, keep)
        pruned.add(index, reduced, info, start, shared=shared_seconds)
        start = clock(args.device)
        fit = ridge_down(down, gram(h), keep, args.ridge)
        repaired.add(index, (*reduced[:2], fit), info, start, shared=shared_seconds)
        print(f"layer {index + 1}/{len(net.model.layers)}", flush=True)
    common = common_state(net)
    results = [student.save(args.output, common, cfg, source, calibration) for student in (pruned, repaired)]
    if args.summary is not None:
        dump(args.summary, {"variants": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--documents", type=int, default=4)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--device", default="cuda")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
