"""Freeze disjoint PG19 authors and C4 hosts for Math-forward sided compression."""

import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from tokenizers import Tokenizer

from scripts import olmo31_math_forward_exact_qk as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = prior.REPORT.with_name("sided_exact_qk_transfer")
OUT = REPORT / "corpus.json"
SALT = "math31-forward-sides-native-constrained-v2"
LENGTHS = {
    "guide": (65, 97, 129, 129),
    "fit": (65, 97, 129, 129, 129, 129),
    "check": (33, 33, 65, 65, 65, 97, 97, 129, 129, 129, 129, 129, 129, 129, 129, 129),
}


def build():
    if OUT.exists():
        return
    trial = prior.prior.train
    inherited = trial.inherited
    first = prior.prior.REPORT / "qualification_corpus.json"
    second = prior.LOCK
    old = {k: set() for k in ("id", "author", "host", "source_sha256")}
    for f, parts in ((first, ("calibration", "fit", "check")), (second, ("guide", "fit", "check"))):
        data = prior.READ(f)
        for part in parts:
            for row in data[part]:
                for k in old:
                    if row.get(k):
                        old[k].add(row[k])
    plan = prior.freeze()
    tok = Tokenizer.from_file(str(Path(plan["source"]["path"]) / "tokenizer.json"))
    sizes = [n for seq in LENGTHS.values() for n in seq]
    with patch.multiple(trial.pg, SALT=SALT, PG_FIT=0, PG_CHECK=34, PG_PREFIX=129):
        pg, list_hash, list_count = trial.pg.pg_documents(tok)
    books = [r for r in pg["check"] if not any(r.get(k) in old[k] for k in old)]
    if len(books) < len(sizes):
        raise ValueError("Insufficient disjoint new books")
    books = [{**r, "ids": r["ids"][:n]} for r, n in zip(books[:len(sizes)], sizes, strict=True)]
    train = inherited.prior
    verify(train.TRAIN_C4, train.TRAIN_C4_SHA256)
    c4 = []
    with gzip.open(train.TRAIN_C4, "rt", encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            if i >= 65536 or len(c4) == len(sizes):
                break
            name = f"official-c4-en-train-00000/{i}"
            r = hashlib.sha256(f"{SALT}/{name}".encode()).digest()
            if r[0] > 5 or name in old["id"]:
                continue
            row = json.loads(line)
            host = (urlsplit(row["url"]).hostname or "").lower().rstrip(".")
            stamp = hashlib.sha256(train.canonical(row["text"]).encode()).hexdigest()
            if not host or host in old["host"] or stamp in old["source_sha256"]:
                continue
            ids = tok.encode(row["text"][:32768], add_special_tokens=False).ids
            n = sizes[len(c4)]
            if len(ids) < n:
                continue
            offset = int.from_bytes(r[1:5], "big") % (len(ids) - n + 1)
            c4.append({"id": name, "domain": "c4_train", "source_sha256": stamp, "host": host,
                       "token_offset": offset, "ids": ids[offset:offset + n]})
            old["host"].add(host)
            old["source_sha256"].add(stamp)
    if len(c4) != len(sizes):
        raise ValueError("Insufficient disjoint new C4 windows")
    panels, at = {}, 0
    for name, counts in LENGTHS.items():
        end = at + len(counts)
        panels[name] = books[at:end] + c4[at:end]
        at = end
    files = (Path(__file__), first, second, Path(trial.pg.__file__))
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(OUT, panels | {"pins": {str(f): sha(f) for f in files}, "old_sources_excluded": True,
                              "pg19_train_index_sha256": list_hash, "pg19_train_index_count": list_count,
                              "c4_train_archive_sha256": train.TRAIN_C4_SHA256})
    print({k: len(v) for k, v in panels.items()}, flush=True)


if __name__ == "__main__":
    build()
