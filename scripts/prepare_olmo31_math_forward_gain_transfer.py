"""Freeze different long PG19 books and C4 hosts for approximate Math-forward transfer."""

import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from tokenizers import Tokenizer

from scripts import olmo31_math_forward_length_aligned_qk as exact
from scripts.ifeval_run import sha, verify, write_json


REPORT = exact.REPORT.with_name("gain_mask_transfer_approximate")
OUT = REPORT / "corpus.json"
SALT = "math31-forward-gain-mask-approximate-independent-v1"
LENGTHS = {"fit": (129, 257, 257, 513, 513, 1025),
           "check": (129,) * 3 + (257,) * 3 + (513,) * 6 + (1025,) * 12}


def build():
    if OUT.exists():
        return
    root = exact.freeze()
    last = exact.sided
    preparation = last.prior.train
    history = (exact.LOCK, last.LOCK, last.anchor.LOCK, last.prior.REPORT / "qualification_corpus.json")
    fields = ("id", "host", "author", "source_sha256")
    used = {k: set() for k in fields}
    for f in history:
        q = exact.READ(f)
        for split in ("guide", "calibration", "fit", "check"):
            for r in q.get(split, []):
                for k in fields:
                    if r.get(k):
                        used[k].add(r[k])
    tok = Tokenizer.from_file(str(Path(root["source"]["path"]) / "tokenizer.json"))
    lengths = [n for values in LENGTHS.values() for n in values]
    with patch.multiple(preparation.pg, SALT=SALT, PG_FIT=0, PG_CHECK=41, PG_PREFIX=1024):
        pg, listed, nbooks = preparation.pg.pg_documents(tok)
    books = [r for r in pg["check"] if all(r.get(k) not in used[k] for k in fields)]
    if len(books) < len(lengths):
        raise ValueError("Fresh PG19 book reserve is below requested size")
    books = [{**r, "ids": r["ids"][:n]} for r, n in zip(books[:len(lengths)], lengths, strict=True)]
    c4 = []
    source = preparation.inherited.prior
    verify(source.TRAIN_C4, source.TRAIN_C4_SHA256)
    with gzip.open(source.TRAIN_C4, "rt", encoding="utf-8") as f:
        for i, row in enumerate(f):
            if i >= 65536 or len(c4) == len(lengths):
                break
            name = f"official-c4-en-train-00000/{i}"
            h = hashlib.sha256(f"{SALT}/{name}".encode()).digest()
            if h[0] > 8 or name in used["id"]:
                continue
            doc = json.loads(row)
            host = (urlsplit(doc["url"]).hostname or "").lower().rstrip(".")
            signature = hashlib.sha256(source.canonical(doc["text"]).encode()).hexdigest()
            if not host or host in used["host"] or signature in used["source_sha256"]:
                continue
            ids = tok.encode(doc["text"][:32768], add_special_tokens=False).ids
            n = lengths[len(c4)]
            if len(ids) < n:
                continue
            start = int.from_bytes(h[1:5], "big") % (len(ids) - n + 1)
            c4.append({"id": name, "domain": "c4_train", "host": host, "source_sha256": signature,
                       "token_offset": start, "ids": ids[start:start + n]})
            used["host"].add(host)
            used["source_sha256"].add(signature)
    if len(c4) != len(lengths):
        raise ValueError("Fresh C4 host reserve is below requested size")
    pos = 0
    data = {"excluded_previous_corpora_sha256": {str(f): sha(f) for f in history},
            "official_pg19_training_index_sha256": listed, "official_pg19_training_index_books": nbooks,
            "official_c4_train_shard_sha256": source.TRAIN_C4_SHA256}
    for split, n in LENGTHS.items():
        after = pos + len(n)
        data[split] = books[pos:after] + c4[pos:after]
        pos = after
    for key in fields:
        a, b = ({r[key] for r in data[split] if r.get(key)} for split in LENGTHS)
        if a & b:
            raise ValueError(f"New approximate transfer text overlap by {key}")
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(OUT, data)
    print("Frozen larger structural transfer corpora", {k: len(data[k]) for k in LENGTHS}, flush=True)


if __name__ == "__main__":
    build()
