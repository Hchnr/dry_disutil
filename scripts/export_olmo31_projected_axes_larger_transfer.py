"""Transfer the source-admitted projected BF16 head into the pinned 1.612% body."""

import fcntl
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from drydistill.width_search import load_variable
from scripts import olmo31_static_body_compact_overlay as overlay
from scripts.ifeval_run import sha, verify, write_json

ROOT = Path("reports/delta_geometry")
PROJECTED = ROOT / "olmo31_verified_stub_branch/readout/competition_guard/projected_axes"
REPORT = PROJECTED / "larger_transfer"
WORK = Path("/tmp/dry_disutil_20261218") / REPORT.relative_to(ROOT)
BASE_ROLE = "program_projected_math_axes"
ROLE = f"{BASE_ROLE}_larger_compact"
DEST = WORK / ROLE
LARGER = ROOT / "olmo31_arithmetic_joint_holdout/larger_compact/model.json"
DENSE = ROOT / "olmo31_native_math_holdout/role_readout_fit/model.json"
SOURCE = PROJECTED / BASE_ROLE / "checkpoints.json"
LOCK = PROJECTED / "protocol.json"
CONSTRUCTION = PROJECTED / f"{BASE_ROLE}.json"
CHECKPOINTS = REPORT / "checkpoints.json"
PINS = {
    LARGER: "e16bd775da63dfedb8a16c4f1ac626113850e576e19f4f6138dc2a649bfa4381",
    DENSE: "b5c4b77a2886b83419252bbb2716a7482a58c7911fa8c0b3458e10a8a563f2a7",
    SOURCE: "a360d0b943a61fc8d895cd285149ea2e7feecce06bd73ffac4fd25fbdecb728d",
}
PARAMETERS, REMOVED = 7_180_337_152, 117_673_984
MODEL, KEY = overlay.MODEL, overlay.KEY


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def registered(path):
    record = read(path)
    verify(path.parents[1] / "protocol.json", record["protocol_sha256"])
    external = Path(record["external_receipt"])
    verify(external, record["external_sha256"])
    source = read(external)["models"][record["external_key"]]
    model = record["model"]
    if any(model[key] != source[key] for key in ("path", "parameters", "shards")):
        raise ValueError(f"Registry does not match its pinned physical artifact: {path}")
    return model, external, source


def prepare():
    for path, digest in PINS.items():
        verify(path, digest)
    old, external, native = registered(LARGER)
    parent, _, _ = registered(DENSE)
    prior_audit = external.with_name("physical_audit.json")
    verify(prior_audit, native["physical_audit_sha256"])
    old_audit = read(prior_audit)
    source = read(SOURCE)
    verify(LOCK, source["protocol_sha256"])
    verify(CONSTRUCTION, source["construction_sha256"])
    gate, dense = read(CONSTRUCTION), source["models"][BASE_ROLE]
    name = dense["rewritten_shard"]
    if (
        gate["admitted"] is not True
        or gate["role"] != BASE_ROLE
        or gate["protocol_sha256"] != source["protocol_sha256"]
        or dense["changed_keys"] != [KEY]
        or dense["parameters"] != parent["parameters"]
        or old["parameters"] != PARAMETERS
        or dense["parameters"] - old["parameters"] != REMOVED
        or old["shards"] != {MODEL: old_audit["model_sha256"]}
        or old_audit["checkpoint"] != old["path"]
        or old_audit["physical_parameters"] != PARAMETERS
        or old_audit["standalone"] is not True
        or parent["shards"][name] != dense["source_shards_and_sidecars"][name]
    ):
        raise ValueError("Unexpected source admission or frozen parent identity")
    tokenizer = old["metadata"]["tokenizer.json"]
    for spec in (old, parent, dense):
        verify(Path(spec["path"]) / "tokenizer.json", tokenizer)
    before, packed = Path(parent["path"]) / name, Path(old["path"]) / MODEL
    first, last, _, _ = overlay.head_extent(packed)
    offset, _, _, _ = overlay.head_extent(before)
    before_sha = overlay.verify_heads(packed, first, before, offset, last - first)
    if before_sha != old_audit["matched_full_dense_fit_head_sha256"]:
        raise ValueError("The original larger compact head and dense two-row parent differ")
    print("Exact BF16 parent heads", last - first, before_sha, flush=True)
    row_checks = [row for row in dense["row_round_trip"] if row["changed"]]
    if [row["row"] for row in row_checks] != dense["changed_rows"] or not row_checks:
        raise ValueError("The projection's actual edit coordinates differ from its physical receipt")
    plan = {
        "old_compact": old_audit | {"files": old_audit["model_and_tokenizer_files"]},
        "dense_static": dense | {"source_path": parent["path"], "row_round_trip": row_checks},
        "row_ids": dense["changed_rows"],
    }
    return plan, source, dense, before_sha


def checked_export(folder, scratch, plan, source, dense, before_sha, *, staged):
    with patch.multiple(overlay, REPORT=scratch, DEST=folder, WORK=scratch, LOCK=LOCK):
        overlay.materialize(plan)
    audit = read(scratch / "physical_audit.json")
    packed, direct = folder / MODEL, Path(dense["path"]) / dense["rewritten_shard"]
    start, stop, shape, _ = overlay.head_extent(packed)
    offset, _, _, _ = overlay.head_extent(direct)
    after = overlay.verify_heads(packed, start, direct, offset, stop - start)
    unchanged = audit.pop("same_bytes_outside_25_rows")
    if (
        audit["matched_full_pre_overlay_head_sha256"] != before_sha
        or after != source["identical_full_head_sha256"]
        or unchanged + audit["patched_weight_bytes"] != packed.stat().st_size
    ):
        raise ValueError("The complete head or the preserved native shard bytes differ")
    mapping = folder / "mapping.json"
    original = read(Path(plan["old_compact"]["checkpoint"]) / mapping.name)
    expected_mapping = original | {
        "checkpoint": ".",
        "model_sha256": audit["model_sha256"],
        "projected_axes_larger_transfer": {
            "construction_sha256": source["construction_sha256"],
            "source_compact_model_sha256": plan["old_compact"]["model_sha256"],
            "matched_full_projected_head_sha256": after,
            "exact_changed_rows": plan["row_ids"],
        },
    }
    if staged:
        write_json(mapping, expected_mapping)
    elif read(mapping) != expected_mapping:
        raise ValueError("The immutable published mapping differs")
    model = load_variable(folder, torch.device("cpu"))
    head = dict(model.named_parameters())[KEY].detach()
    count = sum(value.numel() for value in model.parameters())
    if (
        count != PARAMETERS
        or head.dtype != torch.bfloat16
        or head.device.type != "cpu"
        or tuple(head.shape) != shape
        or sha256(head.contiguous().view(torch.uint8).numpy()).hexdigest() != after
    ):
        raise ValueError("Cold native CPU load did not reproduce the registered BF16 head and inventory")
    files = audit["model_and_tokenizer_files"]
    files[mapping.name] = {"sha256": sha(mapping), "bytes": mapping.stat().st_size}
    return audit | {
        "checkpoint": str(DEST),
        "directory_bytes": sum(file["bytes"] for file in files.values()),
        "changed_keys": [KEY],
        "construction_sha256": source["construction_sha256"],
        "matched_full_projected_head_sha256": after,
        "matched_full_projected_head_bytes": stop - start,
        "same_bytes_outside_changed_rows": unchanged,
        "same_non_head_bf16_bytes": 2 * count - (stop - start),
        "registered_rows": dense["registered_rows"],
        "native_cpu_reload": True,
        "quality_qualified": False,
        "pinned_receipts": {str(path): digest for path, digest in PINS.items()},
    }


def publish():
    plan, source, dense, before_sha = prepare()
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    physical = REPORT / "physical_audit.json"
    with (WORK / "larger_transfer.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if DEST.is_symlink() or (DEST.exists() and not DEST.is_dir()):
            raise ValueError("Physical destination must be independent and standalone")
        with TemporaryDirectory(prefix=".larger-transfer-", dir=WORK) as temporary:
            scratch = Path(temporary)
            folder = DEST if DEST.exists() else scratch / ROLE
            proof = checked_export(folder, scratch, plan, source, dense, before_sha, staged=folder != DEST)
            if folder != DEST:
                folder.rename(DEST)
        if physical.exists():
            if read(physical) != proof:
                raise ValueError("The published physical audit differs from its existing receipt")
        else:
            write_json(physical, proof)
        receipt = {
            "protocol_sha256": source["protocol_sha256"],
            "construction_sha256": source["construction_sha256"],
            "physical_audit_sha256": sha(physical),
            "quality_qualified": False,
            "models": {
                ROLE: {
                    "path": str(DEST),
                    "parameters": PARAMETERS,
                    "shards": {MODEL: proof["model_sha256"]},
                    "changed_keys": [KEY],
                }
            },
        }
        if CHECKPOINTS.exists():
            if read(CHECKPOINTS) != receipt:
                raise ValueError("The immutable larger physical checkpoint registration differs")
        else:
            write_json(CHECKPOINTS, receipt)
    print(CHECKPOINTS, sha(CHECKPOINTS), PARAMETERS, proof["model_sha256"], flush=True)


if __name__ == "__main__":
    publish()
