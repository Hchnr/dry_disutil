"""Export exact two-line and margin BF16 heads on the same frozen 5.098% body."""

import argparse
import fcntl
import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from drydistill.width_search import load_variable
from scripts import eval_olmo31_compact_arithmetic_holdout as math
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_transport_validation as code
from scripts import olmo31_static_body_compact_overlay as overlay
from scripts import score_olmo31_margin_transport_larger_utility as margin
from scripts.ifeval_run import sha, verify, write_json

REPORT = margin.MATERIAL / "tail5098_transfer"
WORK = margin.WORK.with_name("tail5098_transfer")
LOCK = REPORT / "protocol.json"
RECEIPT = REPORT / "checkpoints.json"
QUALITY = Path("reports/query_compact/quality_gate_protocol.json")
QUALITY_REPORT = QUALITY.with_name("quality_gate_decisions.json")
BODY = "moment_ffn510"
MODEL, KEY = overlay.MODEL, overlay.KEY
BASE, TARGET = "two_line_tail5098", "margin_transport_tail5098"
ROLES = (BASE, TARGET)
READ = margin.READ
COUNT, DENSE, SOURCE_COUNT = 6_925_971_456, 7_298_011_136, 7_180_337_152
HEADS = {
    BASE: "088297842c37f265017ec1e09b8ef30ab869afcedcf09df902ba0aab46e191cc",
    TARGET: "7d8791c8a0cd01c9c263b42a1f5188a01fa3d05c69de20c36d97e3a3ee3a4646",
}
CHUNK = 16 * 1024 * 1024


def freeze():
    sources = margin.model_sources()
    verify(sources.LARGER, sources.PINS[sources.LARGER])
    parent, _, _ = sources.registered(sources.LARGER)
    candidate = READ(sources.CHECKPOINTS)
    verify(sources.LOCK, candidate["protocol_sha256"])
    verify(sources.CONSTRUCTION, candidate["construction_sha256"])
    audit_path = sources.REPORT / "physical_audit.json"
    verify(audit_path, candidate["physical_audit_sha256"])
    audit = READ(audit_path)
    projected = native.model_record(candidate["models"][margin.ROLE])
    grade = READ(QUALITY)
    root = Path(grade["model_paths"][BODY])
    body = native.model_record(
        {"path": root, "parameters": COUNT, "shards": {MODEL: grade["frozen_files"][BODY][MODEL]["sha256"]}}
    )
    witness = READ(root / "mapping.json")
    code_protocol, math_protocol = code.freeze(), math.freeze()
    if (
        candidate["models"][margin.ROLE]["path"] != audit["checkpoint"]
        or projected["shards"] != {MODEL: audit["model_sha256"]}
        or audit["matched_full_pre_overlay_head_sha256"] != HEADS[BASE]
        or audit["matched_full_projected_head_sha256"] != HEADS[TARGET]
        or parent["parameters"] != SOURCE_COUNT
        or projected["parameters"] != SOURCE_COUNT
        or body["shards"] != {MODEL: witness["model_sha256"]}
        or witness["parameters"] != COUNT
        or witness["original_parameters"] != DENSE
        or len(witness["layers"]) != 32
        or parent["metadata"]["tokenizer.json"] != body["metadata"]["tokenizer.json"]
        or projected["metadata"]["tokenizer.json"] != body["metadata"]["tokenizer.json"]
    ):
        raise ValueError("Unexpected tail5098 body, donor head or tokenizer")
    for n in ("config.json", "mapping.json", "tokenizer.json"):
        verify(grade["frozen_files"][BODY][n]["path"], grade["frozen_files"][BODY][n]["sha256"])
    pinned = (
        Path(__file__),
        QUALITY,
        QUALITY_REPORT,
        sources.CHECKPOINTS,
        audit_path,
        sources.LARGER,
        code.LOCK,
        math.LOCK,
        REPORT / "protocol_pre_row_schema_fix.json",
    )
    plan = {
        "pins": {str(p): sha(p) for p in pinned},
        "body": body,
        "donors": {BASE: parent, TARGET: projected},
        "head_sha256": HEADS,
        "expected_pair_differing_rows": [row["row"] for row in audit["exact_changed_rows"]],
        "code24_rows_sha256": code_protocol["rows_sha256"],
        "fourth_rows_sha256": math_protocol["rows_sha256"],
        "dense_parameters": DENSE,
        "removed_parameters": DENSE - COUNT,
        "report_roles": list(ROLES),
        "scope": (
            "Two frozen complete Math3.1-derived BF16 output heads paired on a byte-identical OLMo-base "
            "tail_transport5098 body. The existing Code24 and fourth arithmetic panels are locked for "
            "retrospective transfer. No tuning; no generation labels used in export."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "protocol.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("The frozen larger topology experiment changed")
        if not LOCK.exists():
            write_json(LOCK, plan)
    return plan


def region(file, start, end):
    file.seek(start)
    for position in range(start, end, CHUNK):
        length = min(CHUNK, end - position)
        block = file.read(length)
        if len(block) != length:
            raise ValueError("Truncated regular checkpoint file")
        yield block


def read_head(path):
    start, end, shape, _ = overlay.head_extent(path)
    with path.open("rb") as shard:
        return b"".join(region(shard, start, end)), shape


def audit_body(before, after, start, end):
    total = before.stat().st_size
    if total != after.stat().st_size:
        raise ValueError("Head overlay changed shard size")
    original, candidate = hashlib.sha256(), hashlib.sha256()
    with before.open("rb") as x, after.open("rb") as y:
        for left, right in ((0, start), (start, end), (end, total)):
            for a, b in zip(region(x, left, right), region(y, left, right), strict=True):
                if left != start and a != b:
                    raise ValueError("A checkpoint byte outside the output head changed")
                original.update(a)
                candidate.update(b)
    return original.hexdigest(), candidate.hexdigest(), total - (end - start)


def export_one(plan, role, stage):
    body = plan["body"]
    base = Path(body["path"])
    src = base / MODEL
    donor = plan["donors"][role]
    donor_path = Path(donor["path"]) / MODEL
    verify(donor_path, donor["shards"][MODEL])
    start, end, shape, entries = overlay.head_extent(src)
    if len(entries) != 355 or any(row["dtype"] != "BF16" for row in entries.values()):
        raise ValueError("Expected the original single-shard all-BF16 inventory")
    target = stage / MODEL
    stage.mkdir(mode=0o700)
    shutil.copyfile(src, target)
    offset, stop, _, _ = overlay.head_extent(donor_path)
    head_hash = hashlib.sha256()
    with donor_path.open("rb") as x, target.open("r+b") as y:
        y.seek(start)
        for block in region(x, offset, stop):
            y.write(block)
            head_hash.update(block)
    if head_hash.hexdigest() != HEADS[role] or stop - offset != end - start:
        raise ValueError("Donor was not the frozen full BF16 head")
    initial, after, preserved = audit_body(src, target, start, end)
    if initial != body["shards"][MODEL]:
        raise ValueError("Frozen body does not match its original quality receipt")
    output_head, _ = read_head(target)
    if hashlib.sha256(output_head).hexdigest() != HEADS[role]:
        raise ValueError("Stored output head failed readback")
    del output_head
    inventory = {MODEL: {"sha256": after, "bytes": target.stat().st_size}}
    for sidecar in base.iterdir():
        if sidecar.name == MODEL:
            continue
        if not sidecar.is_file() or sidecar.is_symlink() or sidecar.suffix == ".safetensors":
            raise ValueError("Expected a standalone body without extra weights")
        path = stage / sidecar.name
        if path.name == "mapping.json":
            old = READ(sidecar)
            write_json(
                path,
                old
                | {
                    "checkpoint": ".",
                    "model_sha256": after,
                    "whole_output_head_transfer": {
                        "source_head": donor["shards"][MODEL],
                        "full_head_sha256": HEADS[role],
                        "body_shard_sha256": initial,
                    },
                },
            )
        else:
            shutil.copyfile(sidecar, path)
            verify(path, sha(sidecar))
        inventory[path.name] = {"sha256": sha(path), "bytes": path.stat().st_size}
    if any(p.is_symlink() or p.stat().st_nlink != 1 for p in stage.iterdir()):
        raise ValueError("Private overlay must be a set of ordinary independent files")
    net = load_variable(stage, torch.device("cpu"))
    w = net.lm_head.weight
    if (
        sum(p.numel() for p in net.parameters()) != COUNT
        or tuple(w.shape) != shape
        or w.dtype != torch.bfloat16
        or hashlib.sha256(w.detach().view(torch.uint8).numpy()).hexdigest() != HEADS[role]
    ):
        raise ValueError("Exact CPU native cold load failed")
    return {
        "path": str(WORK / role),
        "shards": {MODEL: after},
        "parameters": COUNT,
        "changed_keys": [KEY],
        "standalone": True,
        "native_cpu_reload": True,
        "body_shard_sha256": initial,
        "exact_output_head_sha256": HEADS[role],
        "shard_bytes_matching_body_outside_head": preserved,
        "model_and_tokenizer_files": inventory,
        "directory_bytes": sum(x["bytes"] for x in inventory.values()),
    }


def build(plan):
    with (WORK / "export.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if RECEIPT.exists():
            proof = READ(RECEIPT)
            verify(LOCK, proof["protocol_sha256"])
            for model in proof["models"].values():
                verify(Path(model["path"]) / MODEL, model["shards"][MODEL])
            return proof
        if any((WORK / role).exists() for role in ROLES):
            raise ValueError("Unexpected unpublished outputs")
        with TemporaryDirectory(prefix=".tail5098-", dir=WORK) as place:
            temporary = Path(place)
            with ThreadPoolExecutor(max_workers=len(ROLES)) as pool:
                tasks = {role: pool.submit(export_one, plan, role, temporary / role) for role in ROLES}
                models = {role: task.result() for role, task in tasks.items()}
            first, dims = read_head(temporary / BASE / MODEL)
            second, _ = read_head(temporary / TARGET / MODEL)
            size = 2 * dims[1]
            actual = [
                i
                for i in range(dims[0])
                if first[i * size : (i + 1) * size] != second[i * size : (i + 1) * size]
            ]
            if actual != plan["expected_pair_differing_rows"]:
                raise ValueError("Two portable output heads differ outside their original frozen support")
            for role in ROLES:
                (temporary / role).rename(WORK / role)
        proof = {
            "protocol_sha256": sha(LOCK),
            "models": models,
            "pair_differing_rows": actual,
            "quality_qualified": False,
        }
        write_json(RECEIPT, proof)
        return proof


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "export"))
    args = cli.parse_args()
    frozen = freeze()
    print(LOCK, sha(LOCK), flush=True)
    if args.stage == "export":
        print(RECEIPT, build(frozen)["pair_differing_rows"], flush=True)
