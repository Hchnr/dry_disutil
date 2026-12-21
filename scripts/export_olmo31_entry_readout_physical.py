"""Export two frozen, two-row Code3.1 readouts without recasting the checkpoint."""

import argparse
import fcntl
import hashlib
import json
import math
import re
import shutil
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open

from scripts.ifeval_run import sha, verify, write_json

REFERENCE = Path("data/models/olmo-code31")
REVISION = "1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90"
RELATIVE = Path("olmo31_premature_rate_train/shared_answer_readout/entry_vs_eos/physical")
WORK = Path("/tmp/dry_disutil_20261218") / RELATIVE
REPORT = Path(
    "reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/"
    "fixed_scalar/premature_rate_train/shared_answer_readout/entry_vs_eos/physical"
)
ROLES = ("candidate", "mean_control")
TARGET = "lm_head.weight"
IDS = (33413, 16533)
VOCAB, HIDDEN, PARAMETERS = 100_278, 4096, 7_298_011_136
INDEX = "model.safetensors.index.json"
SIDECARS = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    INDEX,
)
CHUNK = 32 * 1024 * 1024
HEX_SHA = re.compile(r"[0-9a-f]{64}")


def read(path):
    return json.loads(path.read_text())


def header(path):
    with path.open("rb") as source:
        (size,) = struct.unpack("<Q", source.read(8))
        if not 0 < size < 100_000_000:
            raise ValueError(f"Unrecognized safetensors header length in {path}")
        tensors = json.loads(source.read(size))
    tensors.pop("__metadata__", None)
    return size + 8, tensors


def trusted_source(spec):
    path = Path(spec["path"]).resolve(strict=True)
    official = read(REFERENCE / "source.json")
    shards = {
        row["path"]: row["lfs"]["oid"]
        for row in official["entries"]
        if row["path"].endswith(".safetensors") and row.get("lfs")
    }
    if official["revision"] != REVISION or official["repo"] != "allenai/Olmo-3.1-7B-RL-Zero-Code":
        raise ValueError("The local official Code3.1 receipt has the wrong identity")
    if spec["shards"] != shards or len(shards) != 3:
        raise ValueError("The frozen source shard hashes differ from the official Code3.1 release")
    sidecars = {name: sha(REFERENCE / name) for name in SIDECARS}
    for name, digest in sidecars.items():
        verify(path / name, digest)
    return path, shards, sidecars


def layout(path, shards):
    index = read(path / INDEX)
    mapped = index["weight_map"]
    observed = {}
    numel = 0
    target_file = mapped[TARGET]
    for filename in shards:
        start, entries = header(path / filename)
        cursor = 0
        for name, tensor in sorted(entries.items(), key=lambda r: r[1]["data_offsets"][0]):
            left, right = tensor["data_offsets"]
            n = math.prod(tensor["shape"])
            if tensor["dtype"] != "BF16" or left != cursor or right - left != 2 * n or name in observed:
                raise ValueError(f"Unexpected source layout for {name}")
            cursor = right
            observed[name] = filename
            numel += n
        if (path / filename).stat().st_size != start + cursor:
            raise ValueError(f"Safetensors payload size mismatch in {filename}")
    if (
        observed != mapped
        or len(observed) != 355
        or numel != PARAMETERS
        or index["metadata"]["total_parameters"] != numel
    ):
        raise ValueError("The source is not the registered full-size Code3.1 parameter layout")
    start, entries = header(path / target_file)
    row = entries[TARGET]
    if row["shape"] != [VOCAB, HIDDEN] or row["dtype"] != "BF16":
        raise ValueError("Code3.1 output head layout changed")
    base = start + row["data_offsets"][0]
    offsets = {token: base + token * HIDDEN * 2 for token in IDS}
    return target_file, offsets


def input_rows(path, plan):
    # Restrict unpickling to bare tensor and primitive data containers.
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    plan_sha = sha(plan)
    if bundle["plan_sha256"] != plan_sha:
        raise ValueError("The tensor bundle does not carry the supplied frozen plan SHA-256")
    if tuple(bundle["ids"]) != IDS or set(bundle["roles"]) != set(ROLES):
        raise ValueError("Expected the ordered two token IDs and the candidate and mean-control arms")
    payload = {}
    for role, rows in bundle["roles"].items():
        if rows.shape != (len(IDS), HIDDEN) or rows.dtype != torch.bfloat16 or not torch.isfinite(rows).all():
            raise ValueError(f"Expected finite physical BF16 [{len(IDS)},{HIDDEN}] rows in {role}")
        payload[role] = {
            token: row.contiguous().view(torch.int16).numpy().tobytes()
            for token, row in zip(IDS, rows, strict=True)
        }
    return bundle["source_spec"], payload, plan_sha


def patch_copy(source, paths, offsets, payload):
    shutil.copyfile(source, paths[ROLES[0]])
    shutil.copyfile(paths[ROLES[0]], paths[ROLES[1]])
    for role, path in paths.items():
        with path.open("r+b") as dst:
            for token, offset in offsets.items():
                dst.seek(offset)
                if dst.write(payload[role][token]) != len(payload[role][token]):
                    raise OSError(f"Short row write in {role}/{token}")


def assert_other_bytes(source, paths, offsets, payload, original_hash):
    """Compare every byte outside both windows and hash all three full shards."""
    windows = sorted((offset, token) for token, offset in offsets.items())
    size = source.stat().st_size
    if any(path.stat().st_size != size for path in paths.values()):
        raise ValueError("A physical arm changed the shard size")
    digests = {name: hashlib.sha256() for name in ("source", *ROLES)}
    originals = {}
    unchanged = 0
    with source.open("rb") as orig, paths[ROLES[0]].open("rb") as one, paths[ROLES[1]].open("rb") as two:
        files = {"source": orig, ROLES[0]: one, ROLES[1]: two}

        def read_bytes(n):
            block = {role: f.read(n) for role, f in files.items()}
            if any(len(b) != n for b in block.values()):
                raise ValueError("Unexpected EOF during the byte audit")
            for role, data in block.items():
                digests[role].update(data)
            return block

        for offset, token in [*windows, (size, None)]:
            while orig.tell() < offset:
                n = min(CHUNK, offset - orig.tell())
                block = read_bytes(n)
                if any(block[r] != block["source"] for r in ROLES):
                    raise ValueError(
                        f"An unexpected byte outside lm_head rows {IDS} changed near offset {orig.tell() - n}"
                    )
                unchanged += n
            if token is not None:
                physical = read_bytes(len(payload[ROLES[0]][token]))
                originals[token] = physical["source"]
                if any(physical[r] != payload[r][token] for r in ROLES):
                    raise ValueError(f"The physical bytes of frozen row {token} changed")
    if digests["source"].hexdigest() != original_hash:
        raise ValueError("The audited source output shard is not the official release")
    return {r: digests[r].hexdigest() for r in ROLES}, originals, unchanged


def check_safetensors(path, payload, original_rows):
    # Independently check the meaning of the verified bytes through the standard reader.
    metrics = []
    with safe_open(path, framework="pt", device="cpu") as reader:
        tensor = reader.get_slice(TARGET)
        if tensor.get_shape() != [VOCAB, HIDDEN]:
            raise ValueError("Exported head has the wrong logical shape")
        for token in IDS:
            frozen = torch.frombuffer(bytearray(payload[token]), dtype=torch.bfloat16)
            old = torch.frombuffer(bytearray(original_rows[token]), dtype=torch.bfloat16)
            got = tensor[token]
            if got.dtype != torch.bfloat16 or not torch.equal(
                got.view(torch.int16), frozen.view(torch.int16)
            ):
                raise ValueError(f"Standard safetensors loader changed physical row {token}")
            metrics.append(
                {
                    "token_id": token,
                    "old_bf16_sha256": hashlib.sha256(original_rows[token]).hexdigest(),
                    "new_bf16_sha256": hashlib.sha256(payload[token]).hexdigest(),
                    "changed_bf16_values": int((old.view(torch.int16) != got.view(torch.int16)).sum()),
                    "squared_displacement": float(
                        (old.to(torch.float64) - got.to(torch.float64)).square().sum()
                    ),
                }
            )
    return metrics


def prepare_ready(bundle, plan, work):
    bundle_sha = sha(bundle)
    source, rows, plan_sha = input_rows(bundle, plan)
    source, shards, sidecars = trusted_source(source)
    target, offsets = layout(source, shards)
    if work.exists():
        ready = read(work / "export_receipts.json")
        for role, receipt in ready.items():
            if (
                receipt["frozen_input_sha256"] != bundle_sha
                or receipt["plan_sha256"] != plan_sha
                or receipt["path"] != str(work / role)
                or receipt["export_source_shards"] != shards
            ):
                raise ValueError("An existing export belongs to a different frozen payload or source")
            path = work / role
            for name, digest in (receipt["shards"] | sidecars).items():
                verify(path / name, digest)
        if set(ready) != set(ROLES):
            raise ValueError("Existing export does not contain both frozen arms")
        return ready

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    tokens = {
        str(i): {
            "piece": tokenizer.id_to_token(i),
            "decoded": tokenizer.decode([i], skip_special_tokens=False),
        }
        for i in IDS
    }
    unchanged = {name: digest for name, digest in shards.items() if name != target}
    with tempfile.TemporaryDirectory(prefix=".entry_readout_stage_", dir=work.parent) as tmp:
        staging = Path(tmp) / "physical"
        staging.mkdir()
        for role in ROLES:
            folder = staging / role
            folder.mkdir()
            for name, digest in sidecars.items():
                shutil.copyfile(source / name, folder / name)
                verify(folder / name, digest)
        paths = {r: staging / r / target for r in ROLES}
        with ThreadPoolExecutor(max_workers=2) as pool:
            certs = [pool.submit(verify, source / name, digest) for name, digest in unchanged.items()]
            patch_copy(source / target, paths, offsets, rows)
            hashes, originals, other_bytes = assert_other_bytes(
                source / target, paths, offsets, rows, shards[target]
            )
            for f in certs:
                f.result()
        print(
            "byte-for-byte source scope verified",
            target,
            other_bytes,
            "unchanged bytes in modified shard",
            flush=True,
        )
        ready = {}
        for role, path in paths.items():
            row_evidence = check_safetensors(path, rows[role], originals)
            for name in unchanged:
                (path.parent / name).symlink_to(source / name)
                if (path.parent / name).resolve(strict=True) != (source / name).resolve(strict=True):
                    raise ValueError("An unchanged shard does not resolve to the certified source")
            ready[role] = {
                "role": role,
                "path": str(work / role),
                "parameters": PARAMETERS,
                "tensor_count": 355,
                "shards": unchanged | {target: hashes[role]},
                "config_sha256": sidecars["config.json"],
                "tokenizer_sha256": sidecars["tokenizer.json"],
                "index_sha256": sidecars[INDEX],
                "native_sidecars_sha256": sidecars,
                "frozen_input_path": str(bundle),
                "frozen_input_sha256": bundle_sha,
                "plan_path": str(plan),
                "plan_sha256": plan_sha,
                "exporter_sha256": sha(Path(__file__)),
                "export_source_path": str(source),
                "export_source_revision": REVISION,
                "export_source_shards": shards,
                "unchanged_source_shards_reused": unchanged,
                "target_tensor": TARGET,
                "target_tensor_shape": [VOCAB, HIDDEN],
                "target_shard": target,
                "ordered_token_ids": list(IDS),
                "token_identity": tokens,
                "verified_unchanged_bytes_in_target_shard": other_bytes,
                "verified_written_spans": {
                    str(token): [offsets[token], offsets[token] + HIDDEN * 2] for token in IDS
                },
                "rows": row_evidence,
                "actual_squared_displacement": sum(r["squared_displacement"] for r in row_evidence),
            }
        verify(bundle, bundle_sha)
        verify(plan, plan_sha)
        write_json(staging / "export_receipts.json", ready)
        staging.rename(work)
    return ready


def run(bundle, plan, work, report):
    work, report = work.absolute(), report.absolute()
    bundle, plan = bundle.resolve(strict=True), plan.resolve(strict=True)
    work.parent.mkdir(parents=True, exist_ok=True)
    with (work.parent / f".{work.name}-entry-readout-export.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = prepare_ready(bundle, plan, work)
        report.mkdir(parents=True, exist_ok=True)
        for role, receipt in ready.items():
            path = report / f"{role}.json"
            if path.exists():
                if read(path) != receipt:
                    raise ValueError(f"A different physical receipt already exists at {path}")
            else:
                incoming = report / f".{role}.json.pending"
                write_json(incoming, receipt)
                incoming.replace(path)
            print(
                role,
                str(path),
                sha(path),
                receipt["shards"][receipt["target_shard"]],
                receipt["actual_squared_displacement"],
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Frozen two-arm BF16 PyTorch tensor bundle")
    cli.add_argument("--plan", type=Path, required=True, help="Exact frozen file named by plan_sha256")
    cli.add_argument("--work-dir", type=Path, default=WORK)
    cli.add_argument("--report-dir", type=Path, default=REPORT)
    opts = cli.parse_args()
    run(opts.input, opts.plan, opts.work_dir, opts.report_dir)
