"""Freeze 512 C4 pages from two unused validation shards, excluding earlier hosts."""

import argparse
import gzip
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

from prepare_compression_cross_domain import C4, C4_CHARACTERS, Source, cached, save
from prepare_query_frontier_confirmation import C4_SECOND

from drydistill.eval_data import sha256

TASK = "wiki_c4_confirmation"
SALT = "drydistill-c4-unused-hosts-v1"
PER_SHARD = 256
PREFIX = "https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/"
SHARDS = tuple(
    Source(name, PREFIX + name, digest, size)
    for name, digest, size in (
        ("c4-validation.00002-of-00008.json.gz", "4bf6b248b0f910dcde2cdf2118d6369d8208c8f9515ec29ab73e531f380b18e2", 41_175_078),
        ("c4-validation.00003-of-00008.json.gz", "082b72c1ec600502df2e4403df6884390c85627ffdf37a5b700397c9a1ac6b8e", 40_728_516),
    )
)


def hostname(url):
    return (urlparse(url).hostname or "").removeprefix("www.")


def text_id(text):
    return hashlib.sha256(text.encode()).hexdigest()


def previous_hosts(folder, task, source):
    path = folder / (task + ".jsonl")
    manifest = json.loads((folder / "manifest.json").read_text())[task]
    if sha256(path) != manifest["sha256"]:
        raise ValueError(f"Previous evaluation corpus changed: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    ids = {int(row["id"].rsplit("-", 1)[1]) for row in rows}
    hosts = {}
    with gzip.open(cached(folder / "cache", source), "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index in ids:
                hosts[index] = hostname(json.loads(line)["url"])
    if set(hosts) != ids or not all(hosts.values()):
        raise ValueError(f"Could not recover every existing document's host: {path}")
    return set(hosts.values()), {text_id(row["text"]) for row in rows}


def pick(path, shard, excluded_hosts, excluded_text):
    candidates = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            host, text = hostname(row["url"]), row["text"]
            if not host or host in excluded_hosts or len(text) < C4_CHARACTERS:
                continue
            key = f"{SALT}/{shard}/{host}/{index}"
            priority = hashlib.sha256(key.encode()).digest()
            if host in candidates and candidates[host][0] <= priority:
                continue
            start = random.Random(key).randint(0, len(text)-C4_CHARACTERS)
            excerpt = text[start:start+C4_CHARACTERS]
            digest = text_id(excerpt)
            if digest not in excluded_text:
                candidates[host] = priority, host, index, start, excerpt, digest
    completed = []
    records = []
    for _, host, index, start, text, digest in sorted(candidates.values()):
        if digest in excluded_text:
            continue
        excluded_hosts.add(host)
        excluded_text.add(digest)
        doc_id = f"c4-host-holdout-{shard}-{index:06d}"
        completed.append({"id": doc_id, "text": text})
        records.append({"id": doc_id, "canonical_hostname": host, "first_character": start, "sha256": digest})
        if len(completed) == PER_SHARD:
            return completed, records
    raise ValueError(f"Insufficient unique C4 documents from {path}")


def run(args):
    hosts_a, texts_a = previous_hosts(args.development, "wiki_c4_validation", C4)
    hosts_b, texts_b = previous_hosts(args.confirmation, TASK, C4_SECOND)
    hosts, fingerprints = hosts_a | hosts_b, texts_a | texts_b
    excluded = len(hosts)
    rows, provenance = [], []
    for index, spec in enumerate(SHARDS, start=2):
        docs, sources = pick(cached(args.output / "cache", spec), index, hosts, fingerprints)
        rows.extend(docs)
        provenance.extend(sources)
    reference = args.output / (TASK + ".jsonl")
    save(reference, "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows))
    save(args.output / "provenance.json", json.dumps(provenance, indent=2)+"\n")
    manifest = {TASK: {
        "items": len(rows), "sha256": sha256(reference), "source_shards": [asdict(spec) for spec in SHARDS],
        "selection": {"hash_salt": SALT, "canonical_hostname_policy": "lowercase URL host without www. prefix",
                      "kept_per_shard": PER_SHARD, "characters_per_excerpt": C4_CHARACTERS,
                      "excluded_host_count": excluded, "exact_excerpt_deduplication": True},
        "excluded_manifests": {str(folder / "manifest.json"): sha256(folder / "manifest.json")
                               for folder in (args.development, args.confirmation)},
        "provenance_sha256": sha256(args.output / "provenance.json"),
    }}
    save(args.output / "manifest.json", json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("data/compression_cross_domain"))
    parser.add_argument("--confirmation", type=Path, default=Path("data/query_frontier_confirmation"))
    parser.add_argument("--output", type=Path, default=Path("data/query_c4_host_holdout"))
    run(parser.parse_args())
