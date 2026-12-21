"""Bind the existing source sidecar hashes required by the frozen exporter."""

from pathlib import Path
from unittest.mock import patch

from scripts import olmo31_teacher_skew_reciprocal as trial
from scripts.ifeval_run import sha, verify, write_json

LOCK = trial.REPORT / "export_sidecar_recovery.json"
original = trial.checked


def checked():
    p = original()
    spec = p["models"]["fixed_masked"]
    manifest = Path(spec["receipt"])
    source = trial.read(manifest)
    model_dir = Path(spec["path"])
    if source["path"] != spec["path"] or spec["shards"] != {"model.safetensors": source["weights_sha256"]}:
        raise ValueError("The fixed source receipt and registered shard disagree")
    for name in ("config", "tokenizer"):
        verify(model_dir / f"{name}.json", source[f"{name}_sha256"])
    plan = {"mapping_protocol_sha256": sha(trial.LOCK), "sources": {str(f): sha(f) for f in (
                Path(__file__), manifest, model_dir / "config.json", model_dir / "tokenizer.json")},
            "method": "Existing source inventory omitted config/tokenizer SHA fields needed for the export "
                      "receipt. Read them from the already pinned original fixed-fusion receipt. Neither "
                      "the geometric weights, bundle, layers, source model nor exporter logic changes."}
    if LOCK.exists():
        if trial.read(LOCK) != plan:
            raise ValueError("The sidecar recovery inputs changed")
    else:
        write_json(LOCK, plan)
    p["models"]["fixed_masked"].update(config_sha256=source["config_sha256"],
                                     tokenizer_sha256=source["tokenizer_sha256"])
    return p


if __name__ == "__main__":
    with patch.object(trial, "checked", checked):
        trial.export()
