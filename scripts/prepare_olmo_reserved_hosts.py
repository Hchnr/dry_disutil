"""Reserve C4 hosts beyond all three existing C4 cohorts without redownloading the shards."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from prepare_c4_host_holdout import (
    C4,
    C4_SECOND,
    PER_SHARD,
    SALT,
    SHARDS,
    TASK,
    cached,
    pick,
    previous_hosts,
    save,
)

from drydistill.eval_data import sha256


def run(args):
    if args.output.exists():
        raise ValueError("Use a separate output directory for the new holdout")
    development = Path("data/compression_cross_domain")
    confirmation = Path("data/query_frontier_confirmation")
    previous = Path("data/query_c4_host_holdout")
    baseline_sources = {folder: json.loads((folder / "manifest.json").read_text())
                        for folder in (development, confirmation, previous)}
    first_hosts, first_texts = previous_hosts(development, "wiki_c4_validation", C4)
    second_hosts, second_texts = previous_hosts(confirmation, TASK, C4_SECOND)
    receipt = previous / "provenance.json"
    old = baseline_sources[previous][TASK]
    if sha256(receipt) != old["provenance_sha256"] or sha256(previous / f"{TASK}.jsonl") != old["sha256"]:
        raise ValueError("Earlier held-out rows or host evidence changed")
    prior_rows = json.loads(receipt.read_text())
    hosts = first_hosts | second_hosts | {row["canonical_hostname"] for row in prior_rows}
    text = first_texts | second_texts | {row["sha256"] for row in prior_rows}
    excluded_hosts = len(hosts)
    documents, evidence = [], []
    for shard, source in enumerate(SHARDS, 2):
        rows, origins = pick(cached(previous / "cache", source), shard, hosts, text)
        documents.extend(rows)
        evidence.extend(origins)
    provenance = args.output / "provenance.json"
    cohort = args.output / f"{TASK}.jsonl"
    args.output.mkdir(parents=True, exist_ok=False)
    save(provenance, json.dumps(evidence, indent=2) + "\n")
    save(cohort, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in documents))
    manifest = {TASK: {"items": len(documents), "sha256": sha256(cohort), "provenance_sha256": sha256(provenance),
                       "shards": [asdict(spec) for spec in SHARDS], "salt": SALT, "per_shard": PER_SHARD,
                       "excluded_hosts": excluded_hosts, "excluded_manifests": {
                           str(folder / "manifest.json"): sha256(folder / "manifest.json")
                           for folder in baseline_sources}}}
    save(args.output / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(len(documents), excluded_hosts, sha256(cohort), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/olmo3_reserved_c4_hosts"))
    run(parser.parse_args())
