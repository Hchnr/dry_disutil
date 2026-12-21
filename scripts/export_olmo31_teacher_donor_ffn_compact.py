"""Transfer one source-admitted dense BF16 FFN matrix into the fixed compact body."""

import argparse
import fcntl
import json
import subprocess
from hashlib import sha256
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from drydistill.width_search import load_variable
from scripts.export_olmo31_entry_readout_physical import INDEX, header
from scripts.export_olmo31_sparse_body_transport import _audit_shard
from scripts.ifeval_run import sha, verify, write_json

REPORT = Path("reports/delta_geometry/olmo31_teacher_donor_ffn")
WORK = Path("/tmp/dry_disutil_20261218/olmo31_teacher_donor_ffn")
EVIDENCE = REPORT / "compact_transfer"
PARENT_CHECK = EVIDENCE / "parent_cpu_check.json"
PHYSICAL = EVIDENCE / "physical_audit.json"
METHOD = REPORT / "method.json"
JOINT = REPORT / "joint_gate" / "protocol.json"
JOINT_SHA256 = "197d8defd88a2fab54363013802f52ab81d1d75f093399100f7e2119bb6c6475"
BRANCH = Path("reports/delta_geometry/olmo31_teacher_donor_native_branch")
COMPACT_FOUNDATION = Path(
    "reports/delta_geometry/olmo31_native_math_holdout/role_readout_fit_compact/model.json"
)
ROLE, COMPACT = "teacher_prior", "teacher_prior_compact"
CONSTRUCTION = REPORT / f"{ROLE}.json"
ADMISSION = REPORT / f"{ROLE}_source.json"
DENSE_CHECKPOINTS = REPORT / f"{ROLE}_checkpoints.json"
DEVELOPMENT_REGISTRATION = REPORT / f"{ROLE}_development_model.json"
DEVELOPMENT_CHECKPOINTS = REPORT / f"{ROLE}_development_checkpoints.json"
REGISTRY = REPORT / f"{COMPACT}_checkpoints.json"
DEST = WORK / COMPACT
MODEL = "model.safetensors"
KEY = "model.layers.31.mlp.down_proj.weight"
SHAPE = (4096, 11008)
COMPACT_REDUCTION = 34_013_184


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def extent(shard):
    base, tensors = header(shard)
    entry = tensors[KEY]
    lower, upper = entry["data_offsets"]
    if (
        entry["dtype"] != "BF16"
        or tuple(entry["shape"]) != SHAPE
        or lower < 0
        or upper - lower != 2 * prod(SHAPE)
        or base + upper > shard.stat().st_size
    ):
        raise ValueError(f"Unexpected native BF16 matrix extent in {shard}")
    return base + lower, upper - lower, tensors


def matrix_bytes(shard, offset, size):
    with shard.open("rb") as stream:
        stream.seek(offset)
        payload = stream.read(size)
    if len(payload) != size:
        raise OSError("Short read of the native BF16 matrix")
    return payload


def parents(verify_compact_file):
    verify(JOINT, JOINT_SHA256)
    method, joint = read(METHOD), read(JOINT)
    dense = method["parent"]
    compact = joint["models"]["role_readout_fit_compact"]
    if dense != joint["models"]["role_readout_fit"] or method["matrix"] != KEY:
        raise ValueError("The dense donor recipient or editable matrix differs from the frozen topology")
    if dense["parameters"] - compact["parameters"] != COMPACT_REDUCTION or set(compact["shards"]) != {MODEL}:
        raise ValueError("The compact artifact is outside the frozen 0.466061% topology")
    frozen = read(COMPACT_FOUNDATION)
    original_receipt = Path(frozen["external_receipt"])
    verify(original_receipt, frozen["external_sha256"])
    original = read(original_receipt)["models"]["role_readout_fit_compact"]
    audit_path = original_receipt.with_name("physical_audit.json")
    verify(audit_path, original["physical_audit_sha256"])
    audit = read(audit_path)
    if (
        frozen["model"] != compact
        or original["shards"] != compact["shards"]
        or original["path"] != compact["path"]
        or audit["checkpoint"] != compact["path"]
        or audit["model_sha256"] != compact["shards"][MODEL]
        or audit["physical_parameters"] != compact["parameters"]
        or not audit["standalone"]
    ):
        raise ValueError(
            "The old compact bytes or package identity differ from the prior cold-verified release"
        )
    source_dir, compact_dir = Path(dense["path"]), Path(compact["path"])
    tokenizer_sha = dense["metadata"]["tokenizer.json"]
    if tokenizer_sha != compact["metadata"]["tokenizer.json"]:
        raise ValueError("Dense and compact parents do not share exact tokenizer coordinates")
    verify(source_dir / "tokenizer.json", tokenizer_sha)
    verify(source_dir / "config.json", dense["metadata"]["config.json"])
    verify(source_dir / INDEX, dense["metadata"][INDEX])
    files = audit["model_and_tokenizer_files"]
    if set(files) != {p.name for p in compact_dir.iterdir()}:
        raise ValueError("The compact package does not have the frozen standalone inventory")
    for name, record in files.items():
        path = compact_dir / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size != record["bytes"]:
            raise ValueError(f"The compact package extent changed: {name}")
        if name != MODEL or verify_compact_file:
            verify(path, record["sha256"])
    mapping = read(compact_dir / "mapping.json")
    if (
        mapping["model_sha256"] != compact["shards"][MODEL]
        or mapping["physical_parameters"] != compact["parameters"]
    ):
        raise ValueError("The parent mapping does not describe the pinned compact model")
    dense_name = read(source_dir / INDEX)["weight_map"][KEY]
    dense_shard, compact_shard = source_dir / dense_name, compact_dir / MODEL
    verify(dense_shard, dense["shards"][dense_name])
    before, n, _ = extent(dense_shard)
    base, m, inventory = extent(compact_shard)
    if (
        n != m
        or any(q["dtype"] != "BF16" for q in inventory.values())
        or sum(prod(q["shape"]) for q in inventory.values()) != compact["parameters"]
    ):
        raise ValueError("Native compact matrix or full BF16 inventory changed")
    old = matrix_bytes(dense_shard, before, n)
    if old != matrix_bytes(compact_shard, base, m):
        raise ValueError("The unmodified dense and compact last-down matrices differ")
    report = {
        "pins": {str(p): sha(p) for p in (METHOD, JOINT, COMPACT_FOUNDATION, original_receipt, audit_path)},
        "matrix": KEY,
        "shape": list(SHAPE),
        "dtype": "BF16",
        "same_old_matrix_bytes": n,
        "old_matrix_sha256": sha256(old).hexdigest(),
        "dense_matrix_shard": dense_name,
        "dense_parent": dense,
        "compact_parent": compact,
        "compact_files": files,
        "parameters_removed": COMPACT_REDUCTION,
        "compact_archive_rehashed": verify_compact_file,
        "scope": "CPU parent topology and byte validation only. The source admission and compact evaluation "
        "are separate gates.",
    }
    return report, inventory, base, old


def qualified_source(parent):
    if not ADMISSION.is_file() or not DENSE_CHECKPOINTS.is_file():
        raise ValueError("Awaiting the source score and final source-admitted dense checkpoint receipt")
    score = read(ADMISSION)
    final = read(DENSE_CHECKPOINTS)
    build = read(CONSTRUCTION)
    method = read(METHOD)
    if (
        score["admitted"] is not True
        or score["role"] != ROLE
        or build["role"] != ROLE
        or build["static_candidate"] is not True
        or len(score["genuine_new_strict"]) < method["source_accepts_lower_bound"]
        or score["baseline_strict_losses"]
        or set(final["models"]) != {ROLE}
    ):
        raise ValueError("The locked unforced dense donor source admission did not pass")
    for path, values in (
        (METHOD, (score["method_sha256"], build["method_sha256"], final["method_sha256"])),
        (CONSTRUCTION, (score["construction_sha256"], final["construction_sha256"])),
        (DEVELOPMENT_REGISTRATION, (score["registration_sha256"],)),
        (DEVELOPMENT_CHECKPOINTS, (score["checkpoint_receipt_sha256"],)),
        (BRANCH / "protocol.json", (score["branch_protocol_sha256"],)),
        (Path(score["private_raw"]), (score["private_raw_sha256"],)),
        (Path(build["weight"]), (build["weight_sha256"],)),
    ):
        if len(set(values)) != 1:
            raise ValueError(f"Inconsistent admission digests for {path.name}")
        verify(path, values[0])
    registered = read(DEVELOPMENT_REGISTRATION)
    development = read(DEVELOPMENT_CHECKPOINTS)
    compare_path = BRANCH / "comparison.json"
    verify(compare_path, registered["branch_comparison_sha256"])
    verify(METHOD, registered["method_sha256"])
    verify(CONSTRUCTION, registered["construction_sha256"])
    verify(CONSTRUCTION, development["construction_sha256"])
    spec = final["models"][ROLE]
    if (
        registered["role"] != ROLE
        or Path(registered["checkpoint_receipt"]).resolve() != DEVELOPMENT_CHECKPOINTS.resolve()
        or registered["checkpoint_receipt_sha256"] != score["checkpoint_receipt_sha256"]
        or registered["branch_protocol_sha256"] != score["branch_protocol_sha256"]
        or str(Path(registered["model"]["path"]).resolve()) != str(Path(spec["path"]).resolve())
        or spec != development["models"][ROLE]
        or spec["shards"] != registered["model"]["shards"]
        or spec["changed_keys"] != [KEY]
        or spec["parameters"] != parent["dense_parent"]["parameters"]
        or set(spec["shards"]) != {MODEL}
    ):
        raise ValueError("The final dense checkpoint is not the exact model whose source score was admitted")
    source = Path(spec["path"])
    for name in ("config.json", "tokenizer.json", "generation_config.json"):
        verify(source / name, parent["dense_parent"]["metadata"][name])
    dense_file = source / MODEL
    verify(dense_file, spec["shards"][MODEL])
    start, n, inventory = extent(dense_file)
    if sum(prod(q["shape"]) for q in inventory.values()) != spec["parameters"] or (
        spec["identical_other_tensors"] != len(inventory) - 1
    ):
        raise ValueError("The admitted dense artifact no longer has the native matrix-only inventory")
    payload_file = Path(build["weight"])
    expected_at, expected_n, payload_keys = extent(payload_file)
    if set(payload_keys) != {KEY} or n != expected_n:
        raise ValueError("The frozen construction bundle is not precisely one BF16 target matrix")
    payload = matrix_bytes(dense_file, start, n)
    if payload != matrix_bytes(payload_file, expected_at, expected_n):
        raise ValueError("The physical dense model does not contain the exact admitted BF16 construction")
    evidence = {
        f.name: sha(f)
        for f in (
            METHOD,
            CONSTRUCTION,
            ADMISSION,
            DENSE_CHECKPOINTS,
            DEVELOPMENT_REGISTRATION,
            DEVELOPMENT_CHECKPOINTS,
            compare_path,
        )
    }
    return spec, payload, evidence


def native_check(folder, payload, expected):
    model = load_variable(folder, torch.device("cpu"))
    matrix = dict(model.named_parameters())[KEY]
    count = sum(x.numel() for x in model.parameters())
    if (
        matrix.dtype != torch.bfloat16
        or matrix.device.type != "cpu"
        or tuple(matrix.shape) != SHAPE
        or matrix.detach().contiguous().view(torch.uint8).numpy().tobytes() != payload
        or count != expected
    ):
        raise ValueError(
            "Cold CPU standalone loader did not preserve the transferred BF16 matrix or inventory"
        )
    return count


def audited_package(folder, parent, inventory, offset, payload, witnesses, check_loader, rewrite_mapping):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("The compact destination must be a standalone directory")
    compact = parent["compact_parent"]
    origin = Path(compact["path"])
    model_sha, unchanged, edited = _audit_shard(
        origin / MODEL, folder / MODEL, [(offset, KEY, payload)], compact["shards"][MODEL]
    )
    at, size, stored = extent(folder / MODEL)
    if at != offset or size != len(payload) or stored != inventory or not edited[0]["changed"]:
        raise ValueError("The compact container layout changed or the admitted matrix has no actual edit")
    if unchanged + len(payload) != (folder / MODEL).stat().st_size:
        raise ValueError("The byte audit did not account for the complete stored stream")
    mapping = read(origin / "mapping.json") | {
        "checkpoint": ".",
        "model_sha256": model_sha,
        "teacher_donor_ffn_compact_transfer": {
            "matrix": KEY,
            "old_model_sha256": compact["shards"][MODEL],
            "old_matrix_sha256": parent["old_matrix_sha256"],
            "new_matrix_sha256": edited[0]["written_bf16_sha256"],
            "dense_construction_sha256": witnesses[CONSTRUCTION.name],
            "source_admission_sha256": witnesses[ADMISSION.name],
            "dense_checkpoint_receipt_sha256": witnesses[DENSE_CHECKPOINTS.name],
        },
    }
    if rewrite_mapping:
        write_json(folder / "mapping.json", mapping)
    if read(folder / "mapping.json") != mapping:
        raise ValueError("The standalone mapping is not bound to the final checkpoint hash and admission")
    if {p.name for p in folder.iterdir()} != set(parent["compact_files"]):
        raise ValueError("A portable sidecar is missing or unexpectedly added")
    files = {}
    for name, expected in parent["compact_files"].items():
        path = folder / name
        if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1:
            raise ValueError("The exported checkpoint must consist of independent native files")
        digest = model_sha if name == MODEL else sha(path)
        if name not in (MODEL, "mapping.json") and digest != expected["sha256"]:
            raise ValueError(f"Configuration or tokenizer sidecar changed: {name}")
        files[name] = {"sha256": digest, "bytes": path.stat().st_size}
    count = native_check(folder, payload, compact["parameters"]) if check_loader else compact["parameters"]
    return {
        "files": files,
        "physical_parameters": count,
        "matrix_replaced_bytes": len(payload),
        "same_bytes_outside_target_matrix": unchanged,
        "safetensors_header_unchanged": True,
        "matrix_byte_audit": edited[0],
    }


def publish():
    parent, inventory, offset, old = parents(verify_compact_file=False)
    dense, payload, witnesses = qualified_source(parent)
    if payload == old:
        raise ValueError("The admitted source does not change the target BF16 matrix")
    count_changed = int(
        np.count_nonzero(np.frombuffer(old, dtype="<u2") != np.frombuffer(payload, dtype="<u2"))
    )
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / ".compact_publish.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if DEST.exists():
            proof = audited_package(DEST, parent, inventory, offset, payload, witnesses, True, False)
        else:
            with TemporaryDirectory(prefix=".teacher-prior-compact-", dir=WORK) as tmp:
                staged = Path(tmp) / COMPACT
                staged.mkdir()
                origin = Path(parent["compact_parent"]["path"])
                for name in parent["compact_files"]:
                    if name != "mapping.json":
                        subprocess.run(
                            ["cp", "--dereference", "--reflink=auto", str(origin / name), str(staged / name)],
                            check=True,
                        )
                with (staged / MODEL).open("r+b") as file:
                    file.seek(offset)
                    if file.write(payload) != len(payload):
                        raise OSError("Short physical matrix write")
                proof = audited_package(staged, parent, inventory, offset, payload, witnesses, True, True)
                staged.rename(DEST)
        proof |= {
            "checkpoint": str(DEST),
            "changed_keys": [KEY],
            "changed_bf16_values": count_changed,
            "dense_model_shards": dense["shards"],
            "source_receipts": witnesses,
            "native_cpu_reload": True,
            "standalone": True,
            "physical_parameters_removed": COMPACT_REDUCTION,
            "compact_parent_audit": parent,
        }
        if PHYSICAL.exists() and read(PHYSICAL) != proof:
            raise ValueError("The existing physical proof describes another checkpoint")
        if not PHYSICAL.exists():
            write_json(PHYSICAL, proof)
        record = {
            "method_sha256": witnesses[METHOD.name],
            "construction_sha256": witnesses[CONSTRUCTION.name],
            "source_admission_sha256": witnesses[ADMISSION.name],
            "dense_checkpoint_receipt_sha256": witnesses[DENSE_CHECKPOINTS.name],
            "physical_audit_sha256": sha(PHYSICAL),
            "models": {
                COMPACT: {
                    "path": str(DEST),
                    "parameters": proof["physical_parameters"],
                    "shards": {MODEL: proof["files"][MODEL]["sha256"]},
                    "changed_keys": [KEY],
                }
            },
        }
        if REGISTRY.exists() and read(REGISTRY) != record:
            raise ValueError("The published compact artifact does not match its immutable registry")
        if not REGISTRY.exists():
            write_json(REGISTRY, record)
    print(
        REGISTRY,
        sha(REGISTRY),
        proof["physical_parameters"],
        proof["matrix_byte_audit"]["written_bf16_sha256"],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check-parents", "publish"))
    if parser.parse_args().mode == "publish":
        publish()
    else:
        report, _, _, _ = parents(verify_compact_file=True)
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        if PARENT_CHECK.exists() and read(PARENT_CHECK) != report:
            raise ValueError("The original CPU parent check describes another topology")
        if not PARENT_CHECK.exists():
            write_json(PARENT_CHECK, report)
        print(
            PARENT_CHECK,
            sha(PARENT_CHECK),
            report["same_old_matrix_bytes"],
            report["old_matrix_sha256"],
            flush=True,
        )


if __name__ == "__main__":
    main()
