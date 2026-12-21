"""Materialize the checksummed, indexless deployment copy of the composed checkpoint."""
from shutil import copyfile

from scripts import eval_olmo_direct_fusion_qk_holdout as evaluation
from scripts.ifeval_run import sha, verify


def package():
    original = evaluation.read_json(evaluation.ENTITY / "fusion.json")
    verify(evaluation.ENTITY / "fusion.json", evaluation.ENTITY_SHA256)
    local = evaluation.stage_files(original)
    metadata = {}
    for name, digest in original["extra_files"].items():
        if name == "model.safetensors.index.json":
            continue
        destination = evaluation.STAGED / name
        verify(evaluation.ENTITY / name, digest)
        if not destination.exists():
            copyfile(evaluation.ENTITY / name, destination)
        verify(destination, digest)
        metadata[name] = digest
    cfg = evaluation.read_json(evaluation.STAGED / "config.json")
    groups = {}
    for kind in ("query", "key"):
        entries = cfg[f"compact_{kind}"]
        groups[kind] = {
            "layers": len(entries),
            "retained_rows_min": min(len(row["keep"]) for row in entries),
            "retained_rows_max": max(len(row["keep"]) for row in entries),
            "rms_repair_rows": sorted({row["rank"] for row in entries}),
        }
    info = {
        "mode": "directional_direct_qk_verified_single_checkpoint", "path": str(evaluation.STAGED),
        "parameters": local["parameters"], "original_parameters": evaluation.ORIGINAL,
        "model_sha256": local["staged_sha256"], "source_composed_receipt_sha256": local["composed_checkpoint_sha256"],
        "single_stage_receipt_sha256": sha(evaluation.STAGED / "stage_receipt.json"),
        "source_shard_sha256": original["shards"], "verified_tensor_count": local["verified_tensors"],
        "model_metadata_sha256": metadata, "compression_percent": 100*(1-local["parameters"]/evaluation.ORIGINAL),
        "qk_structure": groups, "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
    }
    evaluation.seal(evaluation.STAGED / "mapping.json", info)
    evaluation.seal(evaluation.FOLDER / "deployment.json", info)
    return info


if __name__ == "__main__":
    result = package()
    print(result["path"], result["model_sha256"], sha(evaluation.STAGED / "mapping.json"))
