"""Transfer widths and retained channel indices between verified same-structure models."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig

from drydistill.single_export import Student, clock, common_state, file_hash
from drydistill.single_probe import dump, load, projections


def compatible(source, target):
    keys = (
        "model_type",
        "num_hidden_layers",
        "intermediate_size",
        "hidden_size",
        "hidden_act",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    )
    if any(source.get(k) != target.get(k) for k in keys):
        raise ValueError("Channel transfer requires a shared FFN and residual topology")


@torch.inference_mode()
def run(args):
    cfg = json.loads(Path("configs/single.json").read_text())
    cfg["models"]["target"] = {"path": str(args.target)}
    target_cfg = AutoConfig.from_pretrained(args.target, local_files_only=True).to_dict()
    source_digest = file_hash(args.source / "tokenizer.json")
    if file_hash(args.target / "tokenizer.json") != source_digest:
        raise ValueError("Channel transfer requires identical model tokenizers")
    manifest = json.loads((args.source / "mapping.json").read_text())
    compatible(json.loads((args.source_teacher / "config.json").read_text()), target_cfg)
    reported = manifest["config"]["models"].get(args.source_teacher.name)
    if not reported or Path(reported["path"]).resolve() != args.source_teacher.resolve():
        raise ValueError("Source teacher disagrees with the transferred mapping")
    if not (args.source_teacher / "source.json").is_file() or not (args.target / "source.json").is_file():
        raise ValueError("Source and target base checkpoints need provenance")
    net, _ = load("target", cfg, args.device)
    layers = manifest["layers_zero_based"]
    if set(map(int, layers)) != set(range(target_cfg["num_hidden_layers"])):
        raise ValueError("Non-complete reference channel mapping")
    widths = [len(layers[str(i)]["keep"]) for i in range(len(layers))]
    width = widths[0] if len(set(widths)) == 1 else widths
    alias = f"{args.target.name}_from_{args.source.name}"
    students = {tag: Student(f"{alias}_{tag}", width, 0) for tag in args.methods}
    for i, layer in enumerate(net.model.layers):
        g, u, d, _ = projections(layer, True)
        source_ids = layers[str(i)]["keep"]
        if sorted(set(source_ids)) != source_ids or not 0 < len(source_ids) <= len(g):
            raise ValueError(f"Non-canonical selection at layer {i + 1}")
        if min(source_ids) < 0 or max(source_ids) >= len(g):
            raise ValueError("Transferred channel indices are outside the target")
        kept = torch.tensor(source_ids, device=args.device, dtype=torch.long)
        for tag, candidate in students.items():
            start = clock(args.device)
            if tag == "aligned":
                chosen = kept
            elif tag == "norm":
                score = g.float().square().sum(1) + u.float().square().sum(1) + d.float().square().sum(0)
                chosen = score.argsort(descending=True, stable=True)[: widths[i]].sort().values
            else:
                generator = torch.Generator(device=args.device).manual_seed(cfg["seed"] + i)
                permutation = torch.randperm(len(g), device=args.device, generator=generator)
                chosen = permutation[kept].sort().values
            candidate.add(
                i,
                (g[chosen], u[chosen], d[:, chosen]),
                {
                    "keep": chosen.tolist(),
                    "width": widths[i],
                    "reference": tag,
                },
                start,
            )
    shared = common_state(net)
    configs = {
        **cfg,
        "transfer": {
            "source_mapping": str(args.source),
            "mapping_sha256": file_hash(args.source / "mapping.json"),
            "source_checkpoint_manifest_sha256": file_hash(args.source_teacher / "source.json"),
            "target_checkpoint_manifest_sha256": file_hash(args.target / "source.json"),
            "source_calibration_tokens": manifest["calibration_tokens"],
            "target_calibration_tokens": 0,
            "tokenizer_sha256": source_digest,
        },
    }
    exported = {
        tag: student.save(args.output, shared, configs, args.target) for tag, student in students.items()
    }
    dump(args.results / (alias + ".json"), {"provenance": configs["transfer"], "students": exported})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-teacher", type=Path, default=Path("data/models/qwen"))
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--methods",
        choices=["aligned", "norm", "shuffled"],
        nargs="+",
        default=["aligned", "norm", "shuffled"],
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/channel_transfer"))
    parser.add_argument("--results", type=Path, default=Path("results/channel_transfer"))
    run(parser.parse_args())
