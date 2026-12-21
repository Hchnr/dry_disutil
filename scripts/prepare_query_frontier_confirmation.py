"""Prepare a disjoint C4 shard for confirmation of the frozen Q/K candidate."""

import argparse
import gzip
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

from prepare_compression_cross_domain import C4, C4_CHARACTERS, C4_DOCUMENTS, Source, cached, save

from drydistill.eval_data import sha256

C4_SECOND = Source(
    "c4-validation.00001-of-00008.json.gz",
    "https://huggingface.co/datasets/allenai/c4/resolve/"
    "1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00001-of-00008.json.gz",
    "db4c23d7a336032de37dfe2f3ed39653c8afd94004d4e8d9c73c03222299292c",
    40_675_053,
)
TASK = "wiki_c4_confirmation"
SALT = "drydistill-c4-second-shard-confirmation-v1"


def development_hosts(output):
    development = output / "wiki_c4_validation.jsonl"
    digest = json.loads((output / "manifest.json").read_text())["wiki_c4_validation"]["sha256"]
    if sha256(development) != digest:
        raise ValueError("Development C4 contents changed")
    baseline = [json.loads(line) for line in development.read_text().splitlines()]
    dev_ids = {int(row["id"].rsplit("-", 1)[1]) for row in baseline}
    dev_text = {hashlib.sha256(row["text"].encode()).digest() for row in baseline}
    raw = cached(output / "cache", C4)
    hosts = set()
    with gzip.open(raw, "rt", encoding="utf8") as stream:
        for index, line in enumerate(stream):
            if index in dev_ids:
                hosts.add(urlparse(json.loads(line)["url"]).hostname)
    if len(hosts) != C4_DOCUMENTS:
        raise ValueError("Expected the original independent development hostnames")
    return hosts, dev_text


def confirmation(path, excluded, dev_text):
    best = {}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            host = urlparse(row["url"]).hostname
            text = row["text"]
            if not host or host in excluded or len(text) < C4_CHARACTERS:
                continue
            key = f"{SALT}/{host}/{i}"
            score = hashlib.sha256(key.encode()).digest()
            if host in best and best[host][0] <= score:
                continue
            start = random.Random(key).randint(0, len(text) - C4_CHARACTERS)
            text = text[start:start + C4_CHARACTERS]
            if hashlib.sha256(text.encode()).digest() not in dev_text:
                best[host] = score, i, text
    if len(best) < C4_DOCUMENTS:
        raise ValueError("Not enough disjoint C4 hostnames")
    return [
        {"id": f"c4-confirmation-{i:06d}", "text": text}
        for _, i, text in sorted(best.values())[:C4_DOCUMENTS]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("data/compression_cross_domain"))
    parser.add_argument("--output", type=Path, default=Path("data/query_frontier_confirmation"))
    args = parser.parse_args()
    excluded, dev_text = development_hosts(args.development)
    reference = args.output / f"{TASK}.jsonl"
    rows = confirmation(cached(args.output / "cache", C4_SECOND), excluded, dev_text)
    save(reference, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    metadata = {TASK: {
        "items": len(rows), "sha256": sha256(reference), "source": asdict(C4_SECOND),
        "selection": {"hash_salt": SALT, "max_per_hostname": 1, "characters_per_excerpt": C4_CHARACTERS,
                      "excluded_development_hostnames": len(excluded), "excluded_development_exact_text": True},
    }}
    save(args.output / "manifest.json", json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
