"""Freeze source-disjoint TRAIN probes for native K denominator shape selection."""

import hashlib
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

import olmo32b_k_denominator_block45 as block45


bounded, previous = block45.bounded, block45.pairs
data, gains, trial = block45.data, block45.gains, block45.trial
base, shared = block45.base, block45.shared
PARENT = block45.OUT / block45.ROLE
REPORT = block45.REPORT.with_name("k_denominator_native_tiles")
OUT = block45.OUT.with_name(REPORT.name)
SALT = "olmo32b-k-native-tile-denominator-v1"
LENGTHS = (59, 127, 129, 191, 223, 255, 256, 256, 256, 256)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def freeze():
    path = REPORT / "training_windows.json"
    if path.exists():
        return base.read(path)
    official = data.REPORT / "training_windows.json"
    fitted = base.read(official)["windows"]
    old_paths = (bounded.REPORT / "protocol.json", previous.REPORT / "protocol.json", block45.REPORT / "protocol.json")
    used = [row for p in old_paths for row in base.read(p)["archive_windows"]]
    prior_hosts = {r["host"] for r in used if "host" in r}
    prior_hashes = {r["source_sha256"] for r in used}
    books_path = trial.archived.archive.PG_ARCHIVE
    long = base.read(books_path)["training"]["books"]
    if len(long) != 2 or any(len(r["ids"]) < 1537 for r in long):
        raise ValueError("Expected the historical long training prefixes")
    fixed_c4 = sorted((r for r in fitted["fit"] if r["domain"] == "c4_train"), key=lambda r: digest(f"{SALT}/fit/{r['id']}"))[:2]
    if len(fixed_c4) != 2 or any(len(r["ids"]) != 257 for r in fixed_c4):
        raise ValueError("Missing the base B2 natural host probes")
    shape_sources = {"b1_pg19": {"domain": "pg19_train", "id": f"historical/{long[0]['id']}",
                                 "source_sha256": long[0]["source_sha256"], "ids": long[0]["ids"][:1537]},
                     "b2_c4": fixed_c4}
    prior_hosts.update(r["host"] for r in fixed_c4)
    prior_hashes.update(r["source_sha256"] for r in fixed_c4 + long)
    web = sorted((r for rs in fitted.values() for r in rs if r["domain"] == "c4_train" and r["host"] not in prior_hosts
                  and r["source_sha256"] not in prior_hashes), key=lambda r: digest(f"{SALT}/check/{r['id']}"))
    if len(web) < len(LENGTHS):
        raise ValueError("Insufficient independently held C4 TRAIN hosts")
    check_c4 = [r | {"ids": r["ids"][:len_ + 1]} for r, len_ in zip(web, LENGTHS)]
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    with patch.multiple(data.robust.data, SALT=SALT, PG_FIT=0, PG_CHECK=16):
        pg, list_hash, size = data.robust.data.pg_documents(tokenizer)
    used_pg = {r["source_sha256"] for part in fitted.values() for r in part if r["domain"] == "pg19_train"}
    pg = [r for r in pg["check"] if r["source_sha256"] not in used_pg | prior_hashes]
    if len(pg) < len(LENGTHS) + 2:
        raise ValueError("Insufficient fresh PG19 TRAIN books")
    check_pg = [r | {"ids": r["ids"][:len_ + 1]} for r, len_ in zip(pg, LENGTHS)]
    more = []
    for rec in pg[len(LENGTHS):]:
        raw = data.robust.data.download(rec["source"])
        if hashlib.sha256(raw).hexdigest() != rec["source_sha256"]:
            raise ValueError("A frozen official TRAIN source changed")
        text = raw.decode("utf-8-sig")
        left = min(rec["character_offset"], len(text) // 3)
        length = (1533, 1536)[len(more)]
        ids = tokenizer.encode(text[left:left + 16384], add_special_tokens=False).ids[:length + 1]
        if len(ids) == length + 1:
            more.append(rec | {"ids": ids, "character_offset": left})
        if len(more) == 2:
            break
    if len(more) != 2:
        raise ValueError("Missing two independent full-length PG19 TRAIN witnesses")
    files = (Path(__file__), Path(data.robust.data.__file__), official, books_path, PARENT / "tokenizer.json", *old_paths)
    receipt = {"source_sha256": {str(p): shared.sha256(p) for p in files},
               "shape_probe_sources": shape_sources, "archive_windows": check_pg + check_c4 + more,
               "official_pg19_train_list_sha256": list_hash, "official_pg19_train_list_count": size}
    REPORT.mkdir(parents=True, exist_ok=True)
    shared.save(path, receipt)
    print("Frozen K native shape sources, independently held TRAIN windows", len(receipt["archive_windows"]), flush=True)
    return receipt


if __name__ == "__main__":
    freeze()
