"""Verify a frozen compression comparison, then evaluate its unscored inputs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from drydistill.eval_data import sha256
from drydistill.single_export import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/compression_holdout.json"))
    parser.add_argument("--model", choices=("qwen", "smollm2"), required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/v002_benchmark/holdout"))
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())
    models = protocol["models"][args.model]
    for alias, model in models.items():
        folder = Path(model["path"])
        for filename, digest in [
            ("config.json", model["config_sha256"]),
            (model["manifest"], model["manifest_sha256"]),
            ("model.safetensors", model["weight_sha256"]),
        ]:
            if file_hash(folder / filename) != digest:
                raise ValueError(f"frozen checkpoint changed: {alias}/{filename}")
    for task, dataset in protocol["datasets"].items():
        folder = Path(dataset["path"])
        record = json.loads((folder / "manifest.json").read_text())[task]
        if (
            record["items"] != dataset["items"]
            or record["sha256"] != dataset["sha256"]
            or sha256(folder / f"{task}.jsonl") != dataset["sha256"]
        ):
            raise ValueError(f"frozen holdout changed: {task}")
    scoring = protocol["scoring"]
    expected = (scoring["precision"], scoring["paired_bootstrap_seed"], scoring["bootstrap_replicates"])
    if expected != ("bfloat16", 20261218, 10_000):
        raise ValueError("protocol requests a different precision or paired bootstrap procedure")
    for task, dataset in protocol["datasets"].items():
        command = [
            sys.executable,
            "-u",
            "scripts/compression_nll.py",
            "--device",
            args.device,
            "--context",
            str(scoring["context"]),
            "--tokens-per-batch",
            str(scoring["tokens_per_batch"]),
            "--logits-chunk",
            str(scoring["logits_chunk"]),
            "--output",
            str(args.output / args.model / task),
            "--data",
            dataset["path"],
            "--task",
            task,
        ]
        if scoring["cross_entropy"] == "fused":
            command.append("--fused")
        elif scoring["cross_entropy"] != "torch":
            raise ValueError("unknown cross entropy implementation")
        command.extend(["--models", *(f"{name}={data['path']}" for name, data in models.items())])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
