"""Restore the archived fresh C4 source records before running the sealed train trial."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

import olmo32b_rank128_c4_tail as trial


ARCHIVED_SCORER = Path("scripts/score_olmo32b_joint_global_c4.py")
ARCHIVED_SHARDS = (
    Path("/tmp/dry_disutil_20261218/qwen15b_anchor_ffn/c4_validation_shard04.gz"),
    Path("/tmp/dry_disutil_20261218/qwen15b_fold_ffn/c4_validation_shard05.gz"),
)


def freeze():
    original_path = trial.REPORT / "registry_preflight_protocol.json"
    previous = trial.base.read(original_path)
    for file, expected in previous["source_sha256"].items():
        if trial.shared.sha256(Path(file)) != expected:
            raise ValueError(f"An original source changed after provenance preflight: {file}")
    if trial.shared.sha256(trial.SOURCE) != previous["c4_train_sha256"]:
        raise ValueError("Original C4 train source changed")
    provenance = trial.base.read(trial.first.accepted.GLOBAL / "protocol.json")["source_sha256"]
    for path in ARCHIVED_SHARDS:
        if trial.shared.sha256(path) != provenance[str(path)]:
            raise ValueError(f"An archived C4 validation shard changed: {path}")
    plan = previous | {
        "registry_preflight_sha256": trial.shared.sha256(original_path),
        "registry_preflight_repair": "Recover all 96 original global fresh C4 evaluation documents from their "
                                     "locked shard names and raw line indices. Add their verified hosts and "
                                     "full normalized text fingerprints to the exclusion registry. The first "
                                     "preflight stopped before any training window or model was built. No "
                                     "sampling limit, objective, quality gate, or candidate budget was changed.",
        "source_sha256": previous["source_sha256"] | {
            str(p): trial.shared.sha256(p) for p in (Path(__file__), ARCHIVED_SCORER, *ARCHIVED_SHARDS)
        },
    }
    path = trial.REPORT / "protocol.json"
    if path.exists():
        if trial.base.read(path) != plan:
            raise ValueError("The complete provenance protocol changed")
    else:
        trial.shared.save(path, plan)
    return plan


def registry():
    archive = trial.base.read(trial.first.accepted.GLOBAL / "protocol.json")["fresh"]["records"]
    by_shard = defaultdict(dict)
    for row in archive:
        by_shard[row["source"]][int(row["id"].rsplit("-", 1)[1])] = row
    recovered = {}
    for shard in ARCHIVED_SHARDS:
        chosen = by_shard[shard.name]
        with gzip.open(shard, "rt", encoding="utf-8") as stream:
            for line_index, line in enumerate(stream):
                if line_index in chosen:
                    row = json.loads(line)
                    record = chosen[line_index]
                    text = row["text"]
                    host = trial.hostname(row["url"]).lower().rstrip(".")
                    if (host != record["host"] or hashlib.sha256(text.strip().encode()).hexdigest()
                            != record["text_sha256"]):
                        raise ValueError("Archived global fresh raw source does not match its sealed fingerprint")
                    recovered[record["id"]] = host, text
    if len(recovered) != len(archive):
        raise ValueError("A locked global fresh document is absent")
    # Keep the original registry code intact. The provenance list now covers the
    # full archive, including the separate global 04/05 validation shards.
    original_base_read = trial.base.read
    repair_rows = [{"canonical_hostname": host} for host, _ in recovered.values()]

    def read_with_complete_host_provenance(path):
        rows = original_base_read(path)
        if path == trial.FRESH / "provenance.json":
            return rows + repair_rows
        return rows

    with patch.object(trial.base, "read", read_with_complete_host_provenance):
        hosts, digests, shingles, counts = original_registry()
    for host, text in recovered.values():
        hosts.add(host)
        digests.add(hashlib.sha256(trial.canonical(text).encode()).hexdigest())
        shingles.update(trial.words_hashes(text))
    counts["archived_global_c4_validation_04_05"] = len(recovered)
    return hosts, digests, shingles, counts


original_registry = trial.evaluation_overlap_registry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    args = parser.parse_args()
    plan = freeze()
    with patch.object(trial, "evaluation_overlap_registry", registry):
        trial.prepare(plan)
    if args.stage == "run":
        devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
        with ExitStack() as scope:
            for gpu in (5, 6):
                lease = scope.enter_context((trial.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            trial.run(plan, devices)
