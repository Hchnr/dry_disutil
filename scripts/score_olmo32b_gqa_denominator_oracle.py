"""Score the fixed 32B moment mask while retaining its original dense RMS denominator."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import save_file
from score_olmo32b_gqa_frontier import scores
from score_sharded_olmo_qk import PROTOCOL, TASKS, TensorShards, source_index
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs

MODE = "moment3_original_rms"


def build(args, protocol):
    source_mask = args.output / "moment3" / "overlay"
    frozen = json.loads((source_mask / "overlay.json").read_text())
    index = source_index(args.source)
    teacher = sha256(args.source / "source.json")
    if frozen["source_sha256"] != teacher or teacher != protocol["source_files"]["source.json"]:
        raise ValueError("The moment mask does not belong to the original 32B source")
    replacement = frozen["replacement_index"]
    with TensorShards(args.source, index) as original, TensorShards(source_mask, replacement) as compact:
        by_layer = defaultdict(dict)
        for name, file in replacement.items():
            if not name.endswith(("_norm.weight",)):
                continue
            role = name.rsplit(".", 2)[1][0]
            layer = int(name.split(".")[2])
            normalized = original.weight(name)
            keep = frozen["projections"][role][layer]["keep"]
            masked = torch.zeros_like(normalized)
            masked[keep] = normalized[keep]
            if sha256(source_mask / file) != frozen["sha256"][file]:
                raise ValueError(f"Moment compact overlay shard changed: {file}")
            if not torch.equal(compact.weight(name), masked):
                raise ValueError(f"Oracle zero gains do not match the frozen physical mask: {name}")
            by_layer[layer][name] = masked
    output = args.output / MODE / "overlay"
    output.mkdir(parents=True, exist_ok=True)
    hashes, weights = {}, {}
    for layer, values in sorted(by_layer.items()):
        filename = f"layer-{layer + 1:02d}.safetensors"
        save_file(values, output / filename, metadata={"format": "pt"})
        hashes[filename] = sha256(output / filename)
        weights.update({name: filename for name in values})
    if set(weights) != {name for name in replacement if name.endswith("_norm.weight")}:
        raise ValueError("Some moment norm replacements were not verified")
    save(
        output / "overlay.json",
        {
            "source_sha256": teacher,
            "projections": {},
            "replacement_index": weights,
            "sha256": hashes,
            "saved_parameters": 0,
            "original_student_overlay_sha256": sha256(source_mask / "overlay.json"),
            "parent_freeze_sha256": sha256(args.output / "freeze.json"),
            "parameters": protocol["source_parameters"],
            "scorer_sha256": sha256(__file__),
        },
    )


@torch.inference_mode()
def main(args):
    protocol = json.loads((args.output / "freeze.json").read_text())
    protocol_file = args.output / MODE / "overlay" / "overlay.json"
    if not protocol_file.exists():
        build(args, protocol)
    if args.prepare_only:
        return
    expected = {
        "parent_freeze_sha256": sha256(args.output / "freeze.json"),
        "original_student_overlay_sha256": sha256(args.output / "moment3" / "overlay" / "overlay.json"),
        "scorer_sha256": sha256(__file__),
    }
    candidate = json.loads(protocol_file.read_text())
    if any(candidate[key] != value for key, value in expected.items()):
        raise ValueError("Original mask or oracle implementation differs from the preselected diagnostic")
    development = json.loads((args.output / "moment3" / "development" / "summary.json").read_text())
    if development["all_cohorts_pass"]:
        raise ValueError("The preselected oracle is only needed for a failed 3% physical mask")
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    prepared = {
        task: (task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
        for task, folder in TASKS.items()
    }
    scores(args, protocol, MODE, "development", prepared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    main(parser.parse_args())
