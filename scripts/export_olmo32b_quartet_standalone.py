"""Materialize the qualified-on-development quartet tensors without a base checkpoint."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from score_olmo32b_ffn import load_variable_sharded
from score_sharded_olmo_qk import TensorShards, source_index

from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = Path("/tmp/dry_disutil_20261218/olmo32b")
LANGUAGE = Path("reports/query_compact/32b_quartet_ffn_protection")
SOURCE = ROOT / "source"
OVERLAY = ROOT / "quartet_ffn_protection/overlay"
DEFAULT_PACKAGE = ROOT / "quartet_ffn_protection/standalone"
EXPECTED = 30_929_622_016
STATIC_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt")


def read(path):
    return json.loads(path.read_text())


def load_standalone(folder, devices, split_at=41):
    """Load all tensors from the package's own index, including compact Q/K and FFN weights."""
    folder = Path(folder)
    manifest = read(folder / "standalone.json")
    descriptor = read(folder / "overlay.json")
    index = folder / "model.safetensors.index.json"
    if (manifest["format"] != "drydistill.olmo32b.quartet.standalone.v1"
            or manifest["parameters"] != EXPECTED or descriptor["replacement_index"]
            or sha256(index) != manifest["index_sha256"]
            or sha256(folder / "overlay.json") != manifest["loader_shape_sha256"]
            or sha256(folder / "source.json") != descriptor["source_sha256"]):
        raise ValueError("The package must contain its own complete frozen tensor index")
    for name, digest in manifest["auxiliary_sha256"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Changed standalone configuration or tokenizer {name}")
    model = load_variable_sharded(folder, devices, split_at, folder)
    if sum(p.numel() for p in model.parameters()) != manifest["parameters"]:
        raise ValueError("The independently loaded model has a different physical parameter count")
    return model


def verify_shard(path, shard_names, tensors):
    with safe_open(path, framework="pt", device="cpu") as saved:
        if set(saved.keys()) != set(shard_names):
            raise ValueError(f"The standalone shard index differs from its file: {path}")
        for name, tensor in tensors.items():
            current = saved.get_tensor(name)
            if current.dtype != torch.bfloat16 or not current.view(torch.int16).equal(tensor.view(torch.int16)):
                raise ValueError(f"Standalone serialization changed an actual weight: {name}")


@torch.inference_mode()
def export(package):
    start = monotonic()
    build = read(LANGUAGE / "construction.json")
    qualifier = read(LANGUAGE / "result.json")
    entry = OVERLAY / "overlay.json"
    structure = read(entry)
    if (not qualifier["development"]["all_cohorts_pass"]
            or build["parameters"] != EXPECTED or sha256(entry) != build["overlay_sha256"]
            or structure["source_sha256"] != sha256(SOURCE / "source.json")
            or qualifier["protocol_sha256"] != build["protocol_sha256"]):
        raise ValueError("The requested standalone weights are not the admitted quartet checkpoint")
    if package.exists():
        raise FileExistsError(package)
    staging = package.with_name("." + package.name + ".incomplete")
    staging.mkdir(parents=True, exist_ok=True)
    index = source_index(SOURCE)
    replacements = structure["replacement_index"]
    if not replacements.keys() <= index.keys():
        raise ValueError("Unknown tensor key in the frozen quartet replacements")
    previous_paths = set(replacements.values())
    if set(structure["sha256"]) != previous_paths:
        raise ValueError("Incomplete physical shard receipts in the quartet")
    by_shard = defaultdict(list)
    for name, file in index.items():
        by_shard[file].append(name)
    for name in STATIC_FILES:
        if (SOURCE / name).is_file():
            shutil.copyfile(SOURCE / name, staging / name)
    counts, file_hashes = {}, {}
    checked_replacements = set()
    with TensorShards(SOURCE, index) as old, TensorShards(OVERLAY, replacements) as new:
        for file, names in sorted(by_shard.items()):
            shard_sources = {replacements[name] for name in names if name in replacements}
            for used in sorted(shard_sources - checked_replacements):
                if sha256(OVERLAY / used) != structure["sha256"][used]:
                    raise ValueError(f"A physical quartet replacement changed: {used}")
                checked_replacements.add(used)
            tensors = {name: (new if name in replacements else old).weight(name) for name in names}
            if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in tensors.values()):
                raise ValueError("The standalone package must contain native contiguous BF16 tensors")
            output = staging / file
            if not output.exists():
                temp = output.with_suffix(".part")
                save_file(tensors, temp, metadata={"format": "pt"})
                temp.replace(output)
            verify_shard(output, names, tensors)
            counts[file] = sum(value.numel() for value in tensors.values())
            file_hashes[file] = sha256(output)
            print("Standalone verified", file, len(names), counts[file], flush=True)
            del tensors
    if sum(counts.values()) != EXPECTED or len(checked_replacements) != len(previous_paths):
        raise ValueError("The physical package has a different count or unreconciled overlay shard")
    index_path = staging / "model.safetensors.index.json"
    save(index_path, {"metadata": {"total_size": EXPECTED * 2, "total_parameters": EXPECTED}, "weight_map": index})
    source = staging / "source.json"
    save(source, {"kind": "standalone_physical_student", "original_source_sha256": structure["source_sha256"],
                  "original_overlay_sha256": build["overlay_sha256"], "physical_parameters": EXPECTED})
    description = staging / "overlay.json"
    save(description, {"source_sha256": sha256(source), "projections": structure["projections"],
                       "ffn_widths": structure["ffn_widths"], "replacement_index": {}, "sha256": file_hashes})
    record = {
        "format": "drydistill.olmo32b.quartet.standalone.v1", "parameters": EXPECTED,
        "dtype": "bfloat16", "shard_sha256": file_hashes, "parameters_by_shard": counts,
        "index_sha256": sha256(index_path), "loader_shape_sha256": sha256(description),
        "auxiliary_sha256": {name: sha256(staging / name) for name in STATIC_FILES if (staging / name).is_file()},
        "tensor_checks": len(index), "original_overlay_sha256": build["overlay_sha256"],
        "teacher_or_overlay_assets_needed_at_load": False,
        "export_seconds": monotonic() - start,
        "configured_path": str(package),
    }
    save(staging / "standalone.json", record)
    staging.rename(package)
    save(LANGUAGE / "standalone_export.json", record | {"package_manifest_sha256": sha256(package / "standalone.json")})
    print("Standalone quartet ready", package, EXPECTED, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PACKAGE)
    args = parser.parse_args()
    torch.set_num_threads(8)
    export(args.output)
