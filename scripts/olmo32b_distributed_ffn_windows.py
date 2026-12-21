"""Freeze multi-block FFN FIT and disjoint TRAIN-only confirmatory texts."""

import hashlib
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

import olmo32b_last_ffn_nested64 as nested


robust, trial = nested.robust, nested.trial
data, base, shared = robust.data, nested.base, nested.shared
REPORT = nested.REPORT.with_name("distributed_ffn_native_packets")
OUT = nested.OUT.with_name(REPORT.name)
SALT = "olmo32b-distributed-early-ffn-native-packets-v1"
FIT_PER_DOMAIN, CHECK_PG, CHECK_C4 = 12, 16, 20
FOCUS = {"train/53259.txt", "official-c4-en-train-00000/5517", "official-c4-en-train-00000/7471"}


def key(row):
    return row["id"] not in FOCUS, hashlib.sha256(f"{SALT}/fit/{row['id']}".encode()).hexdigest()


def freeze():
    destination = REPORT / "training_windows.json"
    if destination.exists():
        return base.read(destination)
    recent = robust.REPORT / "training_windows.json"
    smaller = nested.REPORT / "protocol.json"
    employed = [r for rows in base.read(recent)["windows"].values() for r in rows] + base.read(smaller)["windows"]
    expected = sorted({r["domain"] for r in employed})
    if expected != sorted(robust.DOMAINS) or not FOCUS <= {r["id"] for r in employed}:
        raise ValueError("Missing the frozen previous failure examples")
    fit = [row for domain in robust.DOMAINS for row in
           sorted((r for r in employed if r["domain"] == domain), key=key)[:FIT_PER_DOMAIN]]
    archives = [robust.peak.archived.REPORT / "protocol.json", trial.REPORT / "protocol.json",
                robust.peak.REPORT / "protocol.json"]
    earlier_c4 = base.read(trial.c4.REPORT / "natural_fit_windows.json")
    for path in archives:
        earlier_c4.extend(r for part in base.read(path)["windows"].values() for r in part if r["domain"] == "c4_train")
    historic = employed + earlier_c4
    ids = {r.get("id", r.get("document")) for r in historic}
    hosts = {r["host"] for r in historic if "host" in r}
    hashes = {r.get("source_sha256", r.get("normalized_document_sha256")) for r in historic}
    with patch.multiple(data, SALT=SALT, PG_FIT=0, PG_CHECK=24):
        tokenizer = Tokenizer.from_file(str(trial.PARENT / "tokenizer.json"))
        pg, list_hash, list_size = data.pg_documents(tokenizer)
    books = [r for r in pg["check"] if r["id"] not in ids and r["source_sha256"] not in hashes][:CHECK_PG]
    web = []
    archive = sorted(base.read(trial.c4.SOURCE), key=lambda r: hashlib.sha256(
        f"{SALT}/c4/{r['document']}/{r['position']}".encode()).hexdigest())
    for r in archive:
        ident, host, digest = r["document"], r["host"], r["normalized_document_sha256"]
        if ident in ids or host in hosts or digest in hashes or len(r["ids"]) != data.C4_PREFIX:
            continue
        if not ident.startswith("official-c4-en-train-00000/"):
            raise ValueError("Unexpected C4 TRAIN archive split")
        web.append({"id": ident, "host": host, "domain": "c4_train", "source_sha256": digest,
                    "token_offset": r["position"] - data.C4_PREFIX, "ids": [*r["ids"], r["target"]]})
        ids.add(ident)
        hosts.add(host)
        hashes.add(digest)
        if len(web) == CHECK_C4:
            break
    if len(books) != CHECK_PG or len(web) != CHECK_C4:
        raise ValueError("Unable to guarantee disjoint new TRAIN books and hosts")
    sources = (Path(__file__), Path(data.__file__), recent, smaller, nested.REPORT / "archive_check.json",
               robust.REPORT / "archive_check.json", trial.c4.SOURCE, *archives,
               trial.c4.REPORT / "natural_fit_windows.json",
               trial.PARENT / "tokenizer.json")
    lock = {"sources_sha256": {str(p): shared.sha256(p) for p in sources}, "focus_failure_windows": sorted(FOCUS),
            "pg19_train_list_sha256": list_hash, "pg19_train_list_size": list_size,
            "windows": {"fit": fit, "check": books + web}}
    REPORT.mkdir(parents=True, exist_ok=True)
    shared.save(destination, lock)
    print("Fresh multi-layer protocol windows", {s: len(r) for s, r in lock["windows"].items()}, flush=True)
    return lock


if __name__ == "__main__":
    freeze()
