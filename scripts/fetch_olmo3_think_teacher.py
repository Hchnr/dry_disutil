"""Resume the pinned public Think teacher download in scratch and verify each shard."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts import fetch_models as fetch

REPO = "allenai/Olmo-3-7B-Think"
REVISION = "61748f8c6c5c88533dba6560f211d4d1be51b31a"
SHARDS = (
    "611c266f99a1e0575ba9f595e2f44e103aaa03a0c83b244725d6598aee934a7d",
    "a032a27f1768184ad0d955752e3564c14b7d1c673d1630f0df7429a439da4f41",
    "50ba91f88796c1ed04cacdb9271fa02d213722734dffe05d399eb27bcff7129b",
)
WORK = Path("/tmp/dry_disutil_20261218/olmo3_think_complementarity")


def main(workers):
    folder = WORK / "model"
    folder.mkdir(parents=True, exist_ok=True)
    official = json.loads(fetch.fetch(f"{fetch.HUB}/api/models/{REPO}/tree/{REVISION}"))
    entries = [entry for entry in official if "/" not in entry["path"] and
               entry["path"].endswith((".safetensors", ".json", ".jinja", ".txt"))]
    shards = [entry for entry in entries if entry["path"].endswith(".safetensors")]
    if tuple(entry["lfs"]["oid"] for entry in shards) != SHARDS:
        raise ValueError("The pinned official shard metadata changed")
    manifest = {"repo": REPO, "revision": REVISION, "entries": entries}
    original_manifest = WORK / "official_manifest.json"
    if original_manifest.exists():
        if json.loads(original_manifest.read_text()) != manifest:
            raise ValueError("The frozen official source receipt changed")
    else:
        original_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    for entry in entries:
        old = WORK.parent / "olmo3_think_metadata" / entry["path"]
        path = folder / entry["path"]
        if not path.exists() and fetch.digest(old, entry):
            shutil.copyfile(old, path)
    print("resuming", REVISION, workers, folder, flush=True)
    with ThreadPoolExecutor(workers) as chunks, ThreadPoolExecutor(10) as files:
        pending = [files.submit(fetch.get_file, folder, f"{fetch.HUB}/{REPO}/resolve/{REVISION}/{entry['path']}", entry, chunks)
                   for entry in sorted(entries, key=lambda e: e["size"])]
        for item in as_completed(pending):
            item.result()
    tmp = folder / "source.json.part"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(folder / "source.json")
    print("verified ready", sum(entry["size"] for entry in shards), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=36)
    main(parser.parse_args().workers)
