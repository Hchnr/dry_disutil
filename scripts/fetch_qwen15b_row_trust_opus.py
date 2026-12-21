"""Fetch fixed unused OPUS100 publication rows for posterior row-trust validation."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


OUT = Path("/tmp/dry_disutil_20261218/qwen15b_posterior_row_trust/opus_fresh")
REPO = "Helsinki-NLP/opus-100"
REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
PAIRS = ("ar-en", "en-hi", "en-ja", "en-ru", "en-zh")
OFFSETS = tuple(650000 + 8192 * i for i in range(8))
HINDI_OFFSETS = tuple(530100 + 100 * i for i in range(8))
HEADERS = {"User-Agent": "dry-disutil-row-trust-heldout/1"}


def fetch(task):
    pair, offset = task
    args = {"dataset": REPO, "config": pair, "split": "train", "offset": offset, "length": 100}
    url = "https://datasets-server.huggingface.co/rows?" + urlencode(args)
    dest = OUT / f"fresh-{pair}-{offset}.json"
    if dest.exists():
        contents = dest.read_bytes()
    else:
        for i in range(3):
            try:
                contents = urlopen(Request(url, headers=HEADERS), timeout=15).read()
                break
            except OSError:
                if i == 2:
                    raise
    rows = json.loads(contents)["rows"]
    if [r["row_idx"] for r in rows] != list(range(offset, offset + 100)):
        raise ValueError(f"Unexpected OPUS100 row index range for {pair} {offset}")
    dest.write_bytes(contents)
    return {"file": str(dest), "sha256": sha256(contents).hexdigest(), "pair": pair, "offset": offset,
            "length": 100, "use": "row_trust_fresh", "url": url}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads(urlopen(Request("https://huggingface.co/api/datasets/" + REPO, headers=HEADERS), timeout=15).read())
    if meta["sha"] != REVISION:
        raise ValueError("Pinned OPUS100 revision differs from official rows endpoint")
    tasks = [(pair, offset) for pair in PAIRS for offset in (HINDI_OFFSETS if pair == "en-hi" else OFFSETS)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        manifest = {"repo": REPO, "revision": REVISION, "split": "train", "files": list(pool.map(fetch, tasks))}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Frozen official ranges: {len(manifest['files'])}", flush=True)
