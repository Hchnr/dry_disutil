"""Publish admitted sparse LM-head rows as standalone native shards."""

import argparse
import fcntl
import json
import math
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from scripts import fit_olmo31_sparse_body_transport as fit
from scripts.export_olmo31_entry_readout_physical import (
    CHUNK,
    HIDDEN,
    INDEX,
    PARAMETERS,
    SIDECARS,
    VOCAB,
    header,
)
from scripts.ifeval_run import sha, verify, write_json

KEY = "lm_head.weight"
ROLES = ("forward", "reverse")
RECEIPT = fit.REPORT / "physical_checkpoints.json"


def _read(path):
    return json.loads(Path(path).read_text())


def _publish_receipt(path, evidence):
    """Serialize concurrent exporters without replacing a different receipt."""
    with (fit.WORK / "standalone" / ".receipts.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if path.exists():
            if _read(path) != evidence:
                raise ValueError(f"Existing export receipt differs from the verified model at {path}")
        else:
            write_json(path, evidence)


def _layout(source, files, expected):
    if INDEX not in files or any(Path(name).name != name for name in files):
        raise ValueError("A standalone checkpoint needs an ordinary, flat safetensors inventory")
    index = _read(source / INDEX)
    observed, total, target = {}, 0, None
    for shard in (name for name in files if name.endswith(".safetensors")):
        base, entries = header(source / shard)
        offset = 0
        for name, info in sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]):
            start, stop = info["data_offsets"]
            count = math.prod(info["shape"])
            if name in observed or start != offset or info["dtype"] != "BF16" or stop - start != 2 * count:
                raise ValueError(f"Unexpected physical BF16 tensor layout for {name}")
            total += count
            offset = stop
            observed[name] = shard
            if name == KEY:
                target = shard, base + start, tuple(info["shape"])
        if (source / shard).stat().st_size != base + offset:
            raise ValueError(f"Unexpected safetensors extent in {shard}")
    if (target is None or len(target[2]) != 2 or total != expected or observed != index["weight_map"]
            or index.get("metadata", {}).get("total_parameters", total) != total):
        raise ValueError("The source does not have the frozen head and native parameter inventory")
    return target


def _audit_shard(source, exported, windows, expected_sha):
    """Hash both complete streams while comparing every nonedited byte."""
    size = source.stat().st_size
    if exported.stat().st_size != size:
        raise ValueError("A sparse row write changed the physical shard size")
    original_digest, edited_digest = sha256(), sha256()
    unchanged = 0
    changes = []
    with source.open("rb") as old, exported.open("rb") as new:
        for offset, token, payload in [*windows, (size, None, b"")]:
            while old.tell() < offset:
                length = min(CHUNK, offset - old.tell())
                left, right = old.read(length), new.read(length)
                if len(left) != length or left != right:
                    raise ValueError("Unexpected byte difference outside the registered LM-head rows")
                original_digest.update(left)
                edited_digest.update(right)
                unchanged += length
            if token is not None:
                left, right = old.read(len(payload)), new.read(len(payload))
                if len(left) != len(payload) or right != payload:
                    raise ValueError(f"Incorrect physical BF16 payload for vocabulary row {token}")
                original_digest.update(left)
                edited_digest.update(right)
                changes.append({"row": token, "source_bf16_sha256": sha256(left).hexdigest(),
                                "written_bf16_sha256": sha256(right).hexdigest(),
                                "changed": left != right})
    if original_digest.hexdigest() != expected_sha:
        raise ValueError("The audited source shard differs from the frozen parent")
    return edited_digest.hexdigest(), unchanged, changes


def publish_sparse(source, destination, files, row_ids, rows, expected):
    """Publish one standalone sharded model from CPU BF16 rows and frozen source hashes."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination).absolute()
    if (destination.is_symlink() or destination.resolve() == source
            or source in destination.resolve().parents):
        raise ValueError("The standalone destination must be independent of the frozen source")
    shard, base, shape = _layout(source, files, expected)
    vocab, width = shape
    if (row_ids.device.type != "cpu" or row_ids.dtype != torch.int64 or row_ids.ndim != 1
            or rows.device.type != "cpu" or rows.dtype != torch.bfloat16 or not row_ids.numel()
            or rows.shape != (row_ids.numel(), width) or not torch.isfinite(rows).all()):
        raise ValueError("Expected ordered int64 IDs and their finite CPU BF16 rows")
    indices = row_ids.tolist()
    if indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= vocab:
        raise ValueError("Sparse output row IDs must be unique, sorted and in the native vocabulary")
    windows = [(base + i * width * 2, i, row.detach().contiguous().view(torch.int16).numpy().tobytes())
               for i, row in zip(indices, rows, strict=True)]
    unchanged_files = {name: h for name, h in files.items() if name != shard}
    for name, h in unchanged_files.items():
        verify(source / name, h)

    def audit(folder):
        if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(files):
            raise ValueError("Exported checkpoint does not have the standalone file inventory")
        for name in files:
            path = folder / name
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError(f"Exported file is not independently present: {name}")
        for name, digest in unchanged_files.items():
            verify(folder / name, digest)
        target = folder / shard
        digest, unchanged, changes = _audit_shard(source / shard, target, windows, files[shard])
        with safe_open(target, framework="pt", device="cpu") as reader:
            actual = reader.get_slice(KEY)
            if tuple(actual.get_shape()) != shape:
                raise ValueError("The standard safetensors reader saw a different output head shape")
            for i, row in zip(indices, rows, strict=True):
                observed = actual[i]
                if observed.dtype != torch.bfloat16 or not observed.view(torch.int16).equal(row.view(torch.int16)):
                    raise ValueError(f"Standard BF16 safetensors round-trip failed for vocabulary row {i}")
        return {"path": str(destination), "parameters": expected, "changed_keys": [KEY],
                "changed_rows": [r["row"] for r in changes if r["changed"]], "registered_rows": indices,
                "row_round_trip": changes, "native_head_shape": list(shape), "rewritten_shard": shard,
                "same_bytes_in_rewritten_shard": unchanged, "source_shards_and_sidecars": files,
                "shards": {name: digest if name == shard else files[name] for name in files
                           if name.endswith(".safetensors")},
                "sidecars": {name: h for name, h in files.items() if not name.endswith(".safetensors")},
                "local_weight_dependencies": [], "format": "original_sharded_safetensors"}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f".{destination.name}.publish.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if destination.exists():
            return audit(destination)
        with TemporaryDirectory(prefix=f".{destination.name}-stage-", dir=destination.parent) as folder:
            stage = Path(folder) / "checkpoint"
            stage.mkdir()
            for name in sorted(files):
                subprocess.run(["cp", "--dereference", "--reflink=auto", str(source / name), str(stage / name)],
                               check=True)
            with (stage / shard).open("r+b") as output:
                for offset, token, payload in windows:
                    output.seek(offset)
                    if output.write(payload) != len(payload):
                        raise OSError(f"Short physical output row write for token {token}")
            result = audit(stage)
            stage.rename(destination)
            return result


def export(role="both", *, output=None):
    """Return loadable role specs, or None when frozen construction rejects the candidate."""
    if role not in (*ROLES, "both") or (output is not None and role == "both"):
        raise ValueError("Choose forward, reverse, or both; custom output applies to one arm")
    decision = _read(fit.RESULT)
    verify(fit.LOCK, decision["protocol_sha256"])
    if decision["admitted"] is False:
        return None
    if decision["admitted"] is not True:
        raise ValueError("Missing explicit sparse construction admission")
    plan = _read(fit.LOCK)
    for path, digest in plan["pins"].items():
        verify(path, digest)
    spec = plan["source"]
    if spec["parameters"] != PARAMETERS:
        raise ValueError("The candidate parent is not the OLMo 7B source parameter budget")
    source = Path(spec["path"]).resolve(strict=True)
    portable_path = fit.study.transplant.REPORT / "portable_forward.json"
    portable = _read(portable_path)
    verify(fit.study.transplant.BUILD, portable["source_construction_sha256"])
    files = portable["shards_and_sidecars"]
    shards = {name: h for name, h in files.items() if name.endswith(".safetensors")}
    if (source != Path(portable["path"]).resolve(strict=True) or portable["parameters"] != PARAMETERS
            or shards != spec["shards"] or set(files) != set(shards) | set(SIDECARS)):
        raise ValueError("The sparse fit does not use the verified standalone Math-forward parent")
    if _layout(source, files, PARAMETERS)[2] != (VOCAB, HIDDEN):
        raise ValueError("Unexpected Math-forward source head geometry")
    bundle = Path(decision["tensor_bundle"])
    if bundle.resolve(strict=True) != fit.WEIGHTS.resolve(strict=True):
        raise ValueError("The candidate does not point to the registered sparse bundle")
    verify(bundle, decision["tensor_bundle_sha256"])
    chosen = [attempt for attempt in decision["attempts"] if attempt.get("scale") == decision["scale"]]
    if len(chosen) != 1 or "free_generation" not in chosen[0]:
        raise ValueError("The admitted scale has no registered native source rollout")
    phase = chosen[0]
    verify(phase["source_raw"], phase["source_raw_sha256"])
    evidence = {"protocol_sha256": decision["protocol_sha256"], "construction_sha256": sha(fit.RESULT),
                "tensor_bundle_sha256": decision["tensor_bundle_sha256"], "source_receipt_sha256": sha(portable_path),
                "source_role": portable["source_role"], "source_path": str(source),
                "source_statistics": {"geometry": decision["geometry"], "selected_trial": phase,
                                      "negative_scale": decision["negative_scale"],
                                      "negative_dose": decision["negative_dose"]}}
    models = {}
    with safe_open(bundle, framework="pt", device="cpu") as frozen:
        if (set(frozen.keys()) != {*ROLES, "row_ids"} or frozen.metadata() is None
                or frozen.metadata().get("protocol_sha256") != decision["protocol_sha256"]):
            raise ValueError("The sparse candidates must be bound to the admitted protocol")
        indices = frozen.get_tensor("row_ids")
        if indices.tolist() != decision["geometry"]["rows"]:
            raise ValueError("The candidate row coordinates differ from the source support statistics")
        for arm in ROLES if role == "both" else (role,):
            target = Path(output) if output is not None else fit.WORK / "standalone" / arm
            models[arm] = publish_sparse(source, target, files, indices, frozen.get_tensor(arm), PARAMETERS) | {
                "role": arm, **evidence}
            if output is None:
                _publish_receipt(fit.REPORT / f"standalone_{arm}.json", models[arm])
    if role != "both":
        return models[role]
    receipt = {"models": models, **evidence}
    _publish_receipt(RECEIPT, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*ROLES, "both"), nargs="?", default="both")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = export(args.role, output=args.output)
    if result is None:
        print("Frozen sparse construction was rejected. No physical model published.")
    elif args.role == "both":
        print(RECEIPT, {role: spec["path"] for role, spec in result["models"].items()})
    else:
        print(result["path"], result["parameters"], len(result["changed_rows"]))
