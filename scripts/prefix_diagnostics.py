"""Compare fixed checkpoints on disjoint development text and actual prefix KV caches."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.eval_score import collate, score_batch, wiki_windows
from drydistill.single_export import file_hash
from drydistill.single_probe import dump, inputs


def model(path, device):
    metadata = json.loads((path / "config.json").read_text())
    if "intermediate_sizes" in metadata:
        from drydistill.width_search import load_variable

        return load_variable(path, device)
    net, info = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Non-strict checkpoint load {path}: {info}")
    return net.eval()


def position_intervals(length):
    endpoints = [0, 1, 2, 8, 32, 128, length - 1]
    return [(a, b) for a, b in itertools.pairwise(endpoints) if a < b]


def prefix_cache(net, ids):
    out = net(ids, use_cache=True)
    cache = [(layer.keys.float(), layer.values.float()) for layer in out.past_key_values.layers]
    return torch.stack([torch.stack(pair) for pair in cache]), out.logits[:, -1].float()


def cache_differences(actual, reference):
    kv, logits = actual
    teacher_kv, teacher_logits = reference
    dims = (2, 3, 4, 5)
    ratio = ((kv - teacher_kv).square().sum(dims) / teacher_kv.square().sum(dims).clamp_min(1e-16)).sqrt()
    return {
        "kv_rel_l2_by_layer": ratio.tolist(),
        "logit_relative_l2": float((logits - teacher_logits).norm() / teacher_logits.norm()),
        "top1": int((logits.argmax(dim=1) == teacher_logits.argmax(dim=1)).sum()),
        "prefix_count": len(logits),
    }


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    cfg = json.loads(Path("configs/single.json").read_text())
    specs = [spec.split("=", 1) for spec in args.models]
    if len({spec[0] for spec in specs}) != len(specs):
        raise ValueError("Each model must use a distinct alias")
    teacher = Path(specs[0][1])
    t = Tokenizer.from_file(str(teacher / "tokenizer.json"))
    dev, dev_hash = inputs(cfg, t, "validation", args.device)
    train, _ = inputs(cfg, t, "train", args.device)
    seen_ids = sorted(set(train[: args.budget, 0].tolist()))
    unseen_ids = sorted(set(dev[:, 0].tolist()) - set(seen_ids))
    samples = {
        name: torch.tensor(ids, device=args.device)[:, None]
        for name, ids in (("seen", seen_ids), ("unseen", unseen_ids))
    }
    windows = [next(wiki_windows(str(i), ids, cfg["sequence_length"])) for i, ids in enumerate(dev.tolist())]
    groups = position_intervals(cfg["sequence_length"])
    bodies, refs = {}, {}
    meta = {
        "development_token_sha256": dev_hash,
        "sum_nll_per_document": {},
        "pair_ci_seed": 20261218,
        "prefix_sample_counts": {k: len(v) for k, v in samples.items()},
    }
    for name, folder in specs:
        path = Path(folder)
        net = model(path, args.device)
        nll = []
        for batch in (windows[i : i + 2] for i in range(0, len(windows), 2)):
            d = collate(batch, cfg["sequence_length"] - 1)
            nll.append(score_batch(net, d, chunk=512, fused=False).reshape(len(batch), -1).cpu())
        matrix = torch.cat(nll, dim=0).numpy().astype(np.float64)
        if not np.isfinite(matrix).all():
            raise FloatingPointError(f"Nonfinite loss for {name}")
        all_ref = next(iter(bodies.values()), matrix)
        draws = np.random.default_rng(meta["pair_ci_seed"]).integers(len(matrix), size=(10_000, len(matrix)))
        diff = (matrix - all_ref).mean(axis=1)
        record = {
            "checkpoint": str(path),
            "source_sha256": file_hash(
                path / ("mapping.json" if (path / "mapping.json").is_file() else "source.json")
            ),
            "parameters": sum(p.numel() for p in net.parameters()),
            "ppl": math.exp(matrix.mean()),
            "nll_delta": float(diff.mean()),
            "ppl_ratio_ci95": np.quantile(np.exp(diff[draws].mean(axis=1)), [0.025, 0.975]).tolist(),
            "groups": {
                f"{a}:{b}": {
                    "ppl": math.exp(matrix[:, a:b].mean()),
                    "nll_delta": float((matrix[:, a:b] - all_ref[:, a:b]).mean()),
                }
                for a, b in groups
            },
            "cache": {},
        }
        for split, ids in samples.items():
            if len(ids) == 0:
                continue
            cache = prefix_cache(net, ids)
            refs.setdefault(split, cache)
            record["cache"][split] = cache_differences(cache, refs[split])
        print(
            name,
            round(record["ppl"], 4),
            "relative prefix logits",
            {k: round(v["logit_relative_l2"], 5) for k, v in record["cache"].items()},
            flush=True,
        )
        meta["sum_nll_per_document"][name] = matrix.sum(axis=1).tolist()
        bodies[name] = matrix
        meta.setdefault("models", {})[name] = record
        del net
        torch.cuda.empty_cache()
    dump(args.output, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/prefix/development.json"))
    parser.add_argument(
        "--models", nargs="+", required=True, help="First model is reference, each alias=path"
    )
    run(parser.parse_args())
