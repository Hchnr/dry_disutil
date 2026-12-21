"""Publish a self-contained copy of the verified Math3.1 row-transplant checkpoint."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import eval_olmo31_clause_math_row_transplant as origin
from scripts.export_olmo31_entry_readout_physical import INDEX, header
from scripts.ifeval_run import sha, verify, write_json

DESTINATION = Path("artifacts/olmo31_math_row_transplant")
RECEIPT = origin.REPORT / "portable_forward.json"


def inspect(folder, expected, parameters):
    if folder.is_symlink() or {q.name for q in folder.iterdir()} != set(expected):
        raise ValueError("Portable checkpoint has a different file inventory")
    shards = {name for name in expected if name.endswith(".safetensors")}
    tensors, count = {}, 0
    for name, digest in expected.items():
        f = folder / name
        if f.is_symlink() or not f.is_file():
            raise ValueError("A portable checkpoint file is not independently present")
        verify(f, digest)
        if name not in shards:
            continue
        _, values = header(f)
        tensors |= {key: name for key in values}
        count += sum(math.prod(q["shape"]) for q in values.values())
    declared = json.loads((folder/INDEX).read_text())["weight_map"]
    if tensors != declared or count != parameters:
        raise ValueError("Portable native tensor inventory or parameter count differs")
    return count, sum(q.stat().st_size for q in folder.iterdir())


def export(output):
    _, plan = origin.freeze()
    built = origin.READ(origin.BUILD)
    verify(origin.LOCK, built["protocol_sha256"])
    spec = built["artifacts"]["math_forward"]
    files = spec["shards"] | plan["math_sidecars"]
    source = Path(spec["path"])
    target = output.absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        if target.is_symlink():
            raise ValueError("Destination is a symlink")
        with TemporaryDirectory(prefix=".math_row_export_", dir=target.parent) as scratch:
            stage = Path(scratch) / "model"
            stage.mkdir()
            for name in sorted(files):
                subprocess.run(["cp", "--dereference", "--reflink=auto", "--preserve=mode,timestamps",
                                str(source/name), str(stage/name)], check=True)
            count, size = inspect(stage, files, spec["parameters"])
            stage.rename(target)
    else:
        count, size = inspect(target, files, spec["parameters"])
    info = {"source_construction_sha256": sha(origin.BUILD), "source_role": "math_forward", "path": str(target),
            "parameters": count, "bytes": size, "shards_and_sidecars": files,
            "local_weight_dependencies": [], "format": "original_sharded_safetensors"}
    if output == DESTINATION:
        write_json(RECEIPT, info)
    print(target, count, size, sha(RECEIPT) if output == DESTINATION else "verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DESTINATION)
    export(cli.parse_args().output)
