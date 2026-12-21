"""Open an independently indexed OLMo 32B factor bundle on two devices."""

import argparse
from pathlib import Path

import olmo32b_vocab_branch_metric as experiment
import torch

MANIFEST = "vocab_branch.json"


def seal_bundles():
    plan = experiment.base.read(experiment.REPORT / "protocol.json")
    built = experiment.base.read(experiment.REPORT / "construction.json")
    if experiment.shared.sha256(experiment.REPORT / "protocol.json") != built["protocol_sha256"]:
        raise ValueError("The bundle inputs no longer match the frozen experiment")
    for name, proof in built["roles"].items():
        folder = Path(proof["folder"])
        required = (*experiment.base.STATIC_FILES, "source.json")
        auxiliary = {f: experiment.shared.sha256(folder / f) for f in required if (folder / f).is_file()}
        experiment.shared.save(folder / MANIFEST, {
            "format": "drydistill.olmo32b.vocab_branch.v1", "role": name,
            "vocab_size": plan["vocab_size"], "tail_ids": plan["mask"],
            "physical_parameters": proof["parameters"], "files": proof["files"] | auxiliary,
        })


def load_bundle(folder, devices):
    """Read only files in the supplied bundle and return a native generation model."""
    folder = Path(folder)
    entry = experiment.base.read(folder / MANIFEST)
    if entry["format"] != "drydistill.olmo32b.vocab_branch.v1":
        raise ValueError("Unexpected compact vocabulary bundle format")
    plan = {"vocab_size": entry["vocab_size"], "mask": entry["tail_ids"]}
    proof = {"folder": str(folder), "files": entry["files"], "parameters": entry["physical_parameters"]}
    return experiment.load_artifact(entry["role"], devices, proof, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--devices", nargs=2, default=("cuda:3", "cuda:7"))
    args = parser.parse_args()
    if args.seal:
        seal_bundles()
    if args.folder is not None:
        model = load_bundle(args.folder, args.devices)
        entry = experiment.base.read(args.folder / MANIFEST)
        with torch.inference_mode(), experiment.shared.olmo_layer_rope(model):
            receipt = experiment.generation_check(model, {"mask": entry["tail_ids"]})
        if receipt["native"] != receipt["repeated_without_cache"] or receipt["complete_id_count"] != entry["vocab_size"]:
            raise ValueError("The independent checkpoint did not pass its native generation probe")
        print(receipt)
