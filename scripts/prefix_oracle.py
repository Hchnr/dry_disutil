"""Measure the causal effect of restoring teacher residual states at matched positions."""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from prefix_diagnostics import model, position_intervals
from tokenizers import Tokenizer

from drydistill.eval_score import collate, score_batch, wiki_windows
from drydistill.single_probe import dump, inputs


@contextmanager
def hooks(net, fn):
    handles = [layer.register_forward_hook(fn(i)) for i, layer in enumerate(net.model.layers)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def capture_sites(states, positions):
    def bind(layer):
        def capture(_module, _inputs, output):
            states[layer] = output[:, positions].clone()

        return capture

    return bind


def restore_sites(reference, pos, source_slot, layer_filter):
    def bind(layer):
        def edit(_module, _inputs, output):
            if layer_filter is None or layer in layer_filter:
                corrected = output.clone()
                corrected[:, pos] = reference[layer][:, source_slot]
                return corrected
            return output

        return edit

    return bind


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    cfg = json.loads(Path("configs/single.json").read_text())
    net, student = model(args.teacher, args.device), model(args.student, args.device)
    if net.config.num_hidden_layers != student.config.num_hidden_layers:
        raise ValueError("Expected aligned teacher and student blocks")
    tokenizer = Tokenizer.from_file(str(args.teacher / "tokenizer.json"))
    dev, dev_hash = inputs(cfg, tokenizer, "validation", args.device)
    spec = {
        "position_0_all": (0, None),
        "position_8_all": (8, None),
        "position_32_all": (32, None),
        "position_0_early": (0, range(4)),
        "position_0_middle": (0, range(4, 12)),
    }
    positions = sorted({value[0] for value in spec.values()})
    rows = {name: [] for name in ("teacher", "student", *spec)}
    docs = [next(wiki_windows(str(i), ids, cfg["sequence_length"])) for i, ids in enumerate(dev.tolist())]
    for start in range(0, len(docs), args.batch):
        batch = collate(docs[start : start + args.batch], cfg["sequence_length"] - 1)
        states = {}
        with hooks(net, capture_sites(states, positions)):
            rows["teacher"].append(score_batch(net, batch, chunk=512).cpu())
        rows["student"].append(score_batch(student, batch, chunk=512).cpu())
        for name, (position, layers) in spec.items():
            with hooks(student, restore_sites(states, position, positions.index(position), layers)):
                rows[name].append(score_batch(student, batch, chunk=512).cpu())
        print("oracle windows", start + len(batch.rows), "/", len(docs), flush=True)
    arrays = {
        name: torch.cat(values).reshape(len(docs), -1).numpy().astype(np.float64)
        for name, values in rows.items()
    }
    # Skip the patched query positions themselves in the shared downstream metric.
    common = np.ones(cfg["sequence_length"] - 1, dtype=bool)
    common[positions] = False
    samples = np.random.default_rng(20261218).integers(len(docs), size=(10_000, len(docs)))
    report = {
        "teacher": str(args.teacher),
        "student": str(args.student),
        "development_sha256": dev_hash,
        "positions": positions,
        "oracle": {},
    }
    for name, matrix in arrays.items():
        delta = (matrix[:, common] - arrays["student"][:, common]).mean(1)
        report["oracle"][name] = {
            "ppl": math.exp(matrix.mean()),
            "ppl_on_common_positions": math.exp(matrix[:, common].mean()),
            "mean_delta_nll_vs_student": float(delta.mean()),
            "delta_nll_ci95": np.quantile(delta[samples].mean(1), [0.025, 0.975]).tolist(),
            "ppl_by_group": {
                f"{a}:{b}": math.exp(matrix[:, a:b].mean())
                for a, b in position_intervals(cfg["sequence_length"])
            },
        }
        print(name, report["oracle"][name]["ppl"], report["oracle"][name]["mean_delta_nll_vs_student"])
    dump(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/prefix/oracle.json"))
    run(parser.parse_args())
