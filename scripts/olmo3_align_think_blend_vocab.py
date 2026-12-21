"""Preserve rows of anchor-owned special token aliases before scoring any blend."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import struct
from unittest.mock import patch

import torch

from scripts import olmo3_think_row_transport as base

io, trial = base.io, base.trial
REPORT = base.REPORT / "anchor_alias_rows"
WORK = base.WORK / "anchor_alias_rows"
LOCK = REPORT / "protocol.json"
KEYS = ("model.embed_tokens.weight", "lm_head.weight")


def vocab(path):
    return base.geometry.canonical_vocab(trial.read(path))


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        for f, digest in p["pins"].items():
            io.verify(f, digest)
        return p
    original = base.freeze()
    files = {k: Path(s["path"]) / "tokenizer.json" for k, s in original["sources"].items()}
    dictionaries = {k: vocab(p) for k, p in files.items()}
    anchor = dictionaries["anchor"]
    ids = [i for i, w in anchor.items() if any(words[i] != w for words in dictionaries.values())]
    if len(ids) != 11:
        raise ValueError("Unexpected tokenizer-difference support")
    pins = (Path(__file__), base.LOCK, *files.values())
    plan = {"pins": {str(p): io.sha(p) for p in pins}, "rows": sorted(ids), "vocab_tensors": KEYS,
            "anchor": original["sources"]["anchor"], "rule": "All five unresolved blends retain the anchor "
            "tokenizer. Before generating any score, replace its 11 non-common special token rows with exact "
            "anchor BF16 bytes in embedding and output. The other learned coordinates and physical counts "
            "remain the original registered construction. Preserve reversible row backups and both digests."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def layout(path):
    with path.open("rb") as f:
        width, = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(width)), width + 8


def coordinates(path, key, indexes):
    head, start = layout(path)
    tensor = head[key]
    rows, dims = tensor["shape"]
    if tensor["dtype"] != "BF16" or max(indexes) >= rows:
        raise ValueError(f"Wrong lexical matrix shape or precision for {key}")
    return [(start + tensor["data_offsets"][0] + 2 * dims * i, 2 * dims) for i in indexes]


def read_slices(file, ranges):
    return [os.pread(file.fileno(), length, offset) for offset, length in ranges]


def patch_slices(path, ranges, payloads):
    with path.open("r+b") as file:
        for (offset, length), data in zip(ranges, payloads, strict=True):
            if length != len(data) or os.pwrite(file.fileno(), data, offset) != length:
                raise OSError(f"A stored BF16 row write was incomplete in {path}")
        os.fsync(file.fileno())
        if read_slices(file, ranges) != payloads:
            raise OSError(f"Physical row readback mismatch in {path}")


def align(plan, role):
    aligned = REPORT / f"{role}.json"
    if aligned.exists():
        receipt = trial.read(aligned)
        io.verify(LOCK, receipt["protocol_sha256"])
        return
    original = trial.read(base.REPORT / f"{role}.json")
    io.verify(base.LOCK, original["protocol_sha256"])
    anchor = Path(plan["anchor"]["path"]) / "model.safetensors"
    path = Path(original["model"]["path"])
    index = trial.read(path / "model.safetensors.index.json")["weight_map"]
    shards = dict(original["model"]["shards"])
    for key in plan["vocab_tensors"]:
        shard = path / index[key]
        span = coordinates(shard, key, plan["rows"])
        anchor_span = coordinates(anchor, key, plan["rows"])
        backup = WORK / f"{role}_{key}.bf16"
        with anchor.open("rb") as file:
            correct = read_slices(file, anchor_span)
        if not backup.exists():
            io.verify(shard, shards[shard.name])
            with shard.open("rb") as file:
                before = b"".join(read_slices(file, span))
            temp = backup.with_suffix(".creating")
            with temp.open("wb") as file:
                file.write(before)
                file.flush()
                os.fsync(file.fileno())
            temp.replace(backup)
        else:
            data = backup.read_bytes()
            pieces = []
            for _, width in span:
                pieces.append(data[:width])
                data = data[width:]
            if data:
                raise ValueError("Unexpected backup record size")
            patch_slices(shard, span, pieces)
            io.verify(shard, shards[shard.name])
        patch_slices(shard, span, correct)
        shards[shard.name] = io.sha(shard)
        print(role, key, len(span), "anchor rows restored", flush=True)
    if sum((path / name).stat().st_size for name in shards) != original["safetensors_bytes"]:
        raise ValueError("Aligning token rows changed the checkpoint size")
    record = original | {"protocol_sha256": io.sha(LOCK), "before_alias_protocol_sha256": io.sha(base.LOCK),
                         "original_shards": original["model"]["shards"], "model": {"path": str(path), "shards": shards},
                         "exact_anchor_alias_rows": plan["rows"], "distance_before_alias_restore": True}
    io.write_json(aligned, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("freeze", "align", "evaluate"))
    cli.add_argument("--roles", nargs="+", default=base.ROLES, choices=base.ROLES)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.operation == "align":
        with (WORK / "patch.lease").open("a+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            for role in args.roles:
                align(plan, role)
    elif args.operation == "evaluate":
        with (base.panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            with patch.multiple(base, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
                for role in args.roles:
                    base.evaluate(plan, role, device)
