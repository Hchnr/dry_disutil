"""Preserve the source shard inventory when publishing a two-row readout edit."""

import argparse
import fcntl
import itertools
import math
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from scripts import eval_olmo31_clause_math_row_transplant as sharded
from scripts import fit_olmo31_closed_contract_guard as guarded
from scripts.export_olmo31_entry_readout_physical import CHUNK, INDEX, header
from scripts.ifeval_run import sha, verify, write_json

KEY = "lm_head.weight"
READ = guarded.READ
PROTOCOL = guarded.REPORT/"sharded_export_protocol_v2.json"


def publish_rows(bank, changes, root, name, expected, frozen):
    if set(changes) != {KEY}:
        raise ValueError("The output-contract fit may only replace its two reserved rows")
    source = frozen["source"]
    sizes = {}
    for shard in source["shards"]:
        _, tensors = header(root/shard)
        sizes[shard] = sum(math.prod(c["shape"]) for c in tensors.values())
    if sum(sizes.values()) != expected:
        raise ValueError("Physical parent count does not match the frozen model budget")
    declared = READ(root/INDEX)["weight_map"]
    filename = declared[KEY]
    source_file = root/filename
    start, tensors = header(source_file)
    entry = tensors[KEY]
    if entry["dtype"] != "BF16":
        raise ValueError("Non-BF16 source output head")
    rows, width = entry["shape"]
    old = bank.tensor(KEY)
    computed = changes[KEY]
    print("sharded export weight shapes", tuple(old.shape), tuple(computed.shape), flush=True)
    if computed.ndim != 2 or computed.shape[1] != width or computed.shape[0] < rows:
        raise ValueError("The native head does not cover the registered vocabulary")
    editable = frozen["rows"]
    if sorted(set(editable)) != editable or editable[-1] >= rows:
        raise ValueError("Invalid physical output row indices")
    boundaries = [0, *editable, rows]
    for first,last in itertools.pairwise(boundaries):
        offset = first+int(first in editable)
        if not torch.equal(old[offset:last].view(torch.int16), computed[offset:last].view(torch.int16)):
            raise ValueError("An unregistered stored output row changed")
    start += entry["data_offsets"][0]
    payloads = {start+i*width*2:sharded.bf16_bytes(computed[i]) for i in editable}

    def audit(path):
        digest = sha256()
        unchanged = 0
        with source_file.open("rb") as src, path.open("rb") as physical:
            for offset in [*payloads, source_file.stat().st_size]:
                while src.tell() < offset:
                    length = min(CHUNK, offset-src.tell())
                    source_bytes, observed = src.read(length), physical.read(length)
                    if len(observed) != length or source_bytes != observed:
                        raise ValueError("Byte difference outside the registered LM-head rows")
                    unchanged += length
                    digest.update(observed)
                if offset in payloads:
                    length = len(payloads[offset])
                    src.seek(length, 1)
                    observed = physical.read(length)
                    if observed != payloads[offset]:
                        raise ValueError("Incorrect physical BF16 output row")
                    digest.update(observed)
            if physical.read(1):
                raise ValueError("Export has unexpected trailing bytes")
        return digest.hexdigest(), unchanged

    destination = guarded.WORK/name
    if not destination.exists():
        with TemporaryDirectory(dir=guarded.WORK) as scratch:
            stage = Path(scratch)/name
            stage.mkdir()
            files = source["shards"] | {f:sha(root/f) for f in sharded.SIDECARS if (root/f).is_file()}
            for f in files:
                subprocess.run(["cp","--dereference","--reflink=auto", str(root/f),str(stage/f)],check=True)
            with (stage/filename).open("r+b") as handle:
                for offset,payload in payloads.items():
                    handle.seek(offset)
                    if handle.write(payload) != len(payload):
                        raise OSError("Short physical BF16 row write")
            changed_sha, unchanged = audit(stage/filename)
            for f,digest in files.items():
                if f != filename:
                    verify(stage/f,digest)
            stage.rename(destination)
    else:
        changed_sha, unchanged = audit(destination/filename)
        for f,digest in source["shards"].items():
            if f != filename:
                verify(destination/f,digest)
    return {"path":str(destination.resolve()),"shards": source["shards"]|{filename:changed_sha},
            "parameters":expected,"changed_keys":[KEY],"changed_rows":editable,
            "same_header_and_unchanged_bytes_in_output_shard":unchanged,
            "original_stored_head_shape":[rows,width],"observed_native_head_shape":list(computed.shape),
            "export_protocol_sha256":sha(PROTOCOL)}


def export(gpu):
    plan, frozen = guarded.freeze()
    p = {"pins": {str(f):sha(f) for f in (Path(__file__),guarded.LOCK, guarded.study.transplant.BUILD)},
         "scope": "Use the existing exact, guarded calibration; only change the export mechanism to "
                  "apply two verified physical row writes in a byte-identical copy of source BF16 shards.",
         "export_argument_order": "The frozen calibration calls with parameter count, then role. "
                                  "The original writer expects role, then parameter count.",
         "rows": frozen["rows"]}
    if PROTOCOL.exists() and READ(PROTOCOL)!=p:
        raise ValueError("The physical export plan changed after freezing")
    if not PROTOCOL.exists():
        write_json(PROTOCOL,p)
    writer = guarded.phase.core.prior.replay.old.linear.controls.writer
    lease = guarded.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{gpu}.lease"
    with lease.open("a") as hold, patch.object(
        writer,"write_model",lambda bank,tensor,root,n,name: publish_rows(bank,tensor,root,name,n,frozen)
    ):
        fcntl.flock(hold,fcntl.LOCK_EX)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        guarded.construct(plan,frozen,device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,default=0)
    export(cli.parse_args().gpu)
