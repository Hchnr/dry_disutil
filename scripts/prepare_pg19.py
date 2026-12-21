"""Make an independent, pinned PG-19 slice for compression evaluation."""

import argparse
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from drydistill.eval_data import sha256

REVISION = "4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b"
FILE_LIST_ORIGIN = f"https://huggingface.co/datasets/deepmind/pg19/raw/{REVISION}"
BOOK_ORIGIN = "https://storage.googleapis.com/deepmind-gutenberg"


def download(url):
    response = requests.get(url, timeout=(20, 60))
    response.raise_for_status()
    return response.content


def excerpt(name, length):
    source = f"{BOOK_ORIGIN}/{name}"
    raw = download(source)
    text = raw.decode("utf-8-sig")
    margin = min(2_048, max(0, (len(text) - length) // 2))
    start = random.Random(f"drydistill-pg19-v1/{name}").randint(
        margin, max(margin, len(text) - margin - length)
    )
    data = {"id": "pg19-" + name.replace("/", "-").removesuffix(".txt"), "text": text[start : start + length]}
    provenance = {"source": source, "sha256": hashlib.sha256(raw).hexdigest(), "character_offset": start}
    return data, provenance


def prepare(output, split, length):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    task = f"wiki_pg19_{split}"
    text_path = output / f"{task}.jsonl"
    if task in manifest:
        existing = manifest[task]
        if existing["character_budget"] != length or existing["sha256"] != sha256(text_path):
            raise ValueError(f"changed PG-19 material: {text_path}")
        print(f"{task}: {existing['items']} books verified", flush=True)
        return
    files_url = f"{FILE_LIST_ORIGIN}/data/{split}_files.txt"
    file_list = download(files_url)
    names = sorted(file_list.decode().splitlines())
    items = {"validation": 50, "test": 100}[split]
    if (
        len(set(names)) != items
        or len(names) != items
        or any(not re.fullmatch(rf"{split}/\d+\.txt", name) for name in names)
    ):
        raise ValueError(f"unexpected PG-19 book list: {files_url}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        pairs = list(pool.map(lambda name: excerpt(name, length), names))
    temp = text_path.with_suffix(".part")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r, _ in pairs), encoding="utf8")
    temp.replace(text_path)
    manifest[task] = {
        "source": files_url,
        "source_sha256": hashlib.sha256(file_list).hexdigest(),
        "character_budget": length,
        "items": items,
        "sha256": sha256(text_path),
        "books": {r["id"]: provenance for r, provenance in pairs},
    }
    temp = manifest_path.with_suffix(".part")
    temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    temp.replace(manifest_path)
    print(f"{task}: prepared {items} books", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, default=Path("data/pg19"))
    parser.add_argument("--characters", type=int, default=8_192)
    args = parser.parse_args()
    if args.characters < 512:
        raise ValueError("a book excerpt needs at least 512 characters")
    prepare(args.output, args.split, args.characters)


if __name__ == "__main__":
    main()
