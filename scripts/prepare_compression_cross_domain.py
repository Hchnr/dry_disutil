"""Prepare fixed C4 and BoolQ inputs for independent compression verification."""

import argparse
import gzip
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

import pyarrow.parquet as pq
import requests

from drydistill.eval_data import sha256


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    sha256: str
    size: int


C4 = Source(
    "c4-validation.00000-of-00008.json.gz",
    "https://huggingface.co/datasets/allenai/c4/resolve/"
    "1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00000-of-00008.json.gz",
    "1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f",
    40_471_190,
)
BOOLQ = Source(
    "boolq_validation.parquet",
    "https://huggingface.co/datasets/google/boolq/resolve/"
    "35b264d03638db9f4ce671b711558bf7ff0f80d5/data/validation-00000-of-00001.parquet",
    "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
    1_257_630,
)
C4_SELECTION = "drydistill-c4-validation-v1"
C4_DOCUMENTS = 128
C4_CHARACTERS = 8192


def cached(cache, spec):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / spec.filename
    if target.is_file():
        if target.stat().st_size != spec.size or sha256(target) != spec.sha256:
            raise ValueError(f"fixed source was modified: {target}")
        return target
    tmp = target.with_suffix(target.suffix + ".part")
    h = hashlib.sha256()
    with requests.get(spec.url, stream=True, timeout=(25, 120)) as response, tmp.open("wb") as f:
        response.raise_for_status()
        for chunk in response.iter_content(1024**2):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != spec.sha256 or tmp.stat().st_size != spec.size:
        raise ValueError(f"wrong source byte count or SHA256: {target}")
    tmp.replace(target)
    return target


def c4_documents(path):
    """Choose one eligible page per exact hostname, then select the lowest fixed hashes."""
    best = {}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            host = urlparse(row["url"]).hostname
            text = row["text"]
            if not host or len(text) < C4_CHARACTERS:
                continue
            key = f"{C4_SELECTION}/{host}/{index}"
            score = hashlib.sha256(key.encode()).digest()
            if host in best and score >= best[host][0]:
                continue
            cut = random.Random(key).randint(0, len(text) - C4_CHARACTERS)
            best[host] = score, index, text[cut : cut + C4_CHARACTERS]
    if len(best) < C4_DOCUMENTS:
        raise ValueError("insufficient independent C4 hostnames")
    subset = sorted(best.values())[:C4_DOCUMENTS]
    return [{"id": f"c4-validation-{idx:06d}", "text": text} for _, idx, text in subset]


def boolq_examples(path):
    rows = pq.read_table(path).to_pylist()
    if len(rows) != 3270 or any(type(row["answer"]) is not bool for row in rows):
        raise ValueError("wrong BoolQ development split")
    return [
        {
            "id": f"boolq-dev-{i:05d}",
            "prompt": f"{row['passage'].rstrip()}\nQuestion: {row['question'].rstrip('?')}?\nAnswer:",
            "choices": [" no", " yes"],
            "label": int(row["answer"]),
        }
        for i, row in enumerate(rows)
    ]


def save(path, text):
    if path.exists():
        if path.read_bytes() != text.encode("utf8"):
            raise ValueError(f"fixed output would change: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def prepare(output):
    prepared = (
        ("wiki_c4_validation", C4, c4_documents),
        ("boolq_validation", BOOLQ, boolq_examples),
    )
    manifest = {}
    for task, spec, convert in prepared:
        path = output / f"{task}.jsonl"
        rows = convert(cached(output / "cache", spec))
        save(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        manifest[task] = {"items": len(rows), "sha256": sha256(path), "source": asdict(spec)}
        if task.startswith("wiki_c4"):
            manifest[task]["selection"] = {
                "hash_salt": C4_SELECTION,
                "max_per_hostname": 1,
                "characters_per_excerpt": C4_CHARACTERS,
                "scope": "first English validation shard",
            }
        print(task, manifest[task]["items"], manifest[task]["sha256"], flush=True)
    save(output / "manifest.json", json.dumps(manifest, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/compression_cross_domain"))
    args = p.parse_args()
    prepare(args.output)


if __name__ == "__main__":
    main()
