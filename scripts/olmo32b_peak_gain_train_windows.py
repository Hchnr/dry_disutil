"""Freeze technical TRAIN-only cohorts for a width-cut and RMS-gain exchange."""

import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

import olmo32b_block47_native_packet as block
import olmo32b_exact_gain_codebooks as gains
import olmo32b_rank128_c4_tail as c4


distributed = block.packet.data
nested, robust, trial = distributed.nested, distributed.robust, distributed.trial
base, shared = trial.base, trial.shared
REPORT = gains.REPORT.with_name("peak_width_rms_rebalance")
OUT = gains.OUT.with_name(REPORT.name)
PARENT = gains.OUT / gains.ROLE
SALT = "olmo32b-peak-width-rms-exchange-native-train-v1"
TRAIN_PG, CHECK_PG, C4_PER_PART = 24, 20, 24
C4_PREFIX, TRAIN_SCAN = 256, 8192
FOCUS = {"train/53259.txt", "train/1668.txt", "train/43894.txt"}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def employed_rows():
    sources = (robust.REPORT / "training_windows.json", nested.REPORT / "protocol.json",
               distributed.REPORT / "training_windows.json", distributed.nested.peak.REPORT / "protocol.json",
               trial.REPORT / "protocol.json", trial.archived.REPORT / "protocol.json")
    rows = []
    for path in sources:
        found = base.read(path)["windows"]
        rows.extend(r for block in (found.values() if isinstance(found, dict) else [found]) for r in block)
    return sources, rows


def c4_windows(tokenizer, used):
    if shared.sha256(c4.SOURCE) != c4.SOURCE_SHA256:
        raise ValueError("The pinned official C4 TRAIN shard differs")
    origin = (c4.FRESH / "provenance.json", c4.RESERVE / "provenance.json",
              trial.first.accepted.GLOBAL / "protocol.json")
    hosts = {r["host"] for r in used if "host" in r}
    for item in origin[:2]:
        hosts.update(row["canonical_hostname"].lower().rstrip(".") for row in base.read(item))
    hosts.update(r["host"].lower().rstrip(".") for r in base.read(origin[2])["fresh"]["records"])
    hashes = {r["source_sha256"] for r in used}
    previous = base.read(trial.c4.SOURCE)
    hosts.update(r["host"] for r in previous)
    hashes.update(r["normalized_document_sha256"] for r in previous)
    source_docs = []
    with gzip.open(c4.SOURCE, "rt", encoding="utf-8") as f:
        for pos, line in enumerate(f):
            if pos >= TRAIN_SCAN:
                break
            row = json.loads(line)
            host = c4.hostname(row["url"])
            if host and host not in hosts and len(row["text"]) >= 2048:
                source_docs.append((pos, host, row["text"]))
    picked = []
    for pos, host, text in sorted(source_docs, key=lambda r: digest(f"{SALT}/c4/{r[0]}")):
        document_hash = digest(c4.canonical(text))
        if host in hosts or document_hash in hashes:
            continue
        margin = min(1024, len(text) // 4)
        start = margin + int(digest(f"{SALT}/c4-offset/{pos}")[:16], 16) % max(1, len(text) - margin - 2048)
        ids = tokenizer.encode(text[start:start + 4096], add_special_tokens=False).ids[:C4_PREFIX + 1]
        if len(ids) != C4_PREFIX + 1:
            continue
        picked.append({"id": f"official-c4-en-train-00000/{pos}", "domain": "c4_train", "host": host,
                       "source_sha256": document_hash, "character_offset": start, "ids": ids})
        hosts.add(host)
        hashes.add(document_hash)
        if len(picked) == 2 * C4_PER_PART:
            break
    if len(picked) != 2 * C4_PER_PART:
        raise ValueError("Insufficient distinct official TRAIN hosts after the frozen exclusions")
    return picked[:C4_PER_PART], picked[C4_PER_PART:], origin


def freeze():
    path = REPORT / "training_windows.json"
    if path.exists():
        return base.read(path)
    earlier, used = employed_rows()
    prefix = {r["id"]: r for r in used if r["domain"] == "pg19_train" and len(r["ids"]) == 257}
    fit_pg = sorted(prefix.values(), key=lambda r: (r["id"] not in FOCUS, digest(f"{SALT}/pg-fit/{r['id']}")))[:TRAIN_PG]
    if len(fit_pg) != TRAIN_PG or not FOCUS <= {r["id"] for r in fit_pg}:
        raise ValueError("Missing a frozen historical PG worst case")
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    with patch.multiple(robust.data, SALT=SALT, PG_FIT=0, PG_CHECK=24):
        new_pg, list_hash, list_count = robust.data.pg_documents(tokenizer)
    still_used = {r["id"] for r in used}
    used_hashes = {r["source_sha256"] for r in used}
    check_pg = [r for r in new_pg["check"] if r["id"] not in still_used and r["source_sha256"] not in used_hashes][:CHECK_PG]
    if len(check_pg) != CHECK_PG:
        raise ValueError("Insufficient truly new official PG19 TRAIN books")
    fit_c4, check_c4, origin = c4_windows(tokenizer, used)
    files = (Path(__file__), Path(robust.data.__file__), Path(c4.__file__), PARENT / "tokenizer.json",
             trial.c4.SOURCE, c4.SOURCE, *earlier, *origin)
    lock = {"source_sha256": {str(p): shared.sha256(p) for p in files}, "official_pg19_train_list_sha256": list_hash,
            "official_pg19_train_list_count": list_count, "calibration_focus_pg19_train_ids": sorted(FOCUS),
            "official_c4_train_scan_records": TRAIN_SCAN, "windows": {"fit": fit_pg + fit_c4, "check": check_pg + check_c4}}
    REPORT.mkdir(parents=True, exist_ok=True)
    shared.save(path, lock)
    print("Frozen gain rebalancing TRAIN windows", {p: len(v) for p, v in lock["windows"].items()}, flush=True)
    return lock


if __name__ == "__main__":
    freeze()
