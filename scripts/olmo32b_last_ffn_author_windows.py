"""Freeze disjoint official PG19 TRAIN books and archived C4 TRAIN hosts."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import re
from pathlib import Path

import requests
from tokenizers import Tokenizer

import olmo32b_last_ffn_peak_protected as peak
from prepare_pg19 import BOOK_ORIGIN, FILE_LIST_ORIGIN


trial = peak.trial
REPORT = peak.REPORT.with_name("last_ffn_author_robust")
OUT = peak.OUT.with_name(REPORT.name)
SALT = "olmo32b-author-blocked-last-ffn-train-v1"
PG_FIT, PG_CHECK, C4_FIT, C4_CHECK = 20, 16, 16, 16
PG_PREFIX, C4_PREFIX = 256, 64
TRAIN_LIST = f"{FILE_LIST_ORIGIN}/data/train_files.txt"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def download(url):
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=(8, 28))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise


def pg_documents(tokenizer):
    names_bytes = download(TRAIN_LIST)
    names = names_bytes.decode().splitlines()
    if len(names) != len(set(names)) or len(names) < 20_000 or not all(re.fullmatch(r"train/\d+\.txt", n) for n in names):
        raise ValueError("Expected the pinned official PG19 train book list")
    old = trial.base.read(peak.archived.archive.PG_ARCHIVE)["training"]["books"]
    excluded = {f"train/{r['id']}.txt" for r in old}
    selected = sorted(set(names) - excluded, key=lambda n: sha(f"{SALT}/book/{n}".encode()))[:160]

    def read(name):
        url = f"{BOOK_ORIGIN}/{name}"
        try:
            raw = download(url)
        except requests.RequestException:
            return None
        text = raw.decode("utf-8-sig")
        if len(text) < 16_384:
            return None
        first = max(4096, len(text) // 4)
        last = min(len(text) - 8192, 3 * len(text) // 4)
        offset = first + int(sha(f"{SALT}/offset/{name}".encode())[:16], 16) % max(1, last - first)
        ids = tokenizer.encode(text[offset:offset + 8192], add_special_tokens=False).ids[:PG_PREFIX + 1]
        if len(ids) != PG_PREFIX + 1:
            return None
        match = re.search(r"^Author:\s*(.+)$", text[:4096], flags=re.MULTILINE | re.IGNORECASE)
        author = " ".join(match.group(1).split()).casefold() if match else None
        return {"id": name, "domain": "pg19_train", "source": url, "source_sha256": sha(raw),
                "character_offset": offset, "author": author, "ids": ids}

    books, authors, hashes = [], set(), set()
    with ThreadPoolExecutor(max_workers=12) as pool:
        for start in range(0, len(selected), 16):
            for book in pool.map(read, selected[start:start + 16]):
                if book is None or book["author"] in authors or book["source_sha256"] in hashes:
                    continue
                books.append(book)
                if book["author"]:
                    authors.add(book["author"])
                hashes.add(book["source_sha256"])
            if len(books) >= PG_FIT + PG_CHECK:
                break
    if len(books) < PG_FIT + PG_CHECK:
        raise ValueError("Insufficient usable independent PG19 TRAIN books from the frozen hash order")
    return {"fit": books[:PG_FIT], "check": books[PG_FIT:PG_FIT + PG_CHECK]}, sha(names_bytes), len(names)


def c4_documents():
    employed = [trial.base.read(trial.c4.REPORT / "natural_fit_windows.json")]
    for folder in (peak.archived.REPORT, trial.REPORT, peak.REPORT):
        windows = trial.base.read(folder / "protocol.json")["windows"]
        employed.extend(windows.values() if isinstance(windows, dict) else [windows])
    old = [r for portion in employed for r in portion if r.get("domain", "c4_train") == "c4_train"]
    docs = {r.get("document", r.get("id")) for r in old}
    hosts = {r["host"] for r in old}
    hashes = {r.get("normalized_document_sha256", r.get("source_sha256")) for r in old}
    windows = {"fit": [], "check": []}
    choices = sorted(trial.base.read(trial.c4.SOURCE), key=lambda r: sha(
        f"{SALT}/c4/{r['document']}/{r['position']}".encode()))
    for split, n in (("fit", C4_FIT), ("check", C4_CHECK)):
        for r in choices:
            doc, host, digest = r["document"], r["host"], r["normalized_document_sha256"]
            if doc in docs or host in hosts or digest in hashes or len(r["ids"]) != C4_PREFIX:
                continue
            if not doc.startswith("official-c4-en-train-00000/"):
                raise ValueError("Unexpected archived C4 TRAIN source")
            windows[split].append({"id": doc, "domain": "c4_train", "host": host, "source_sha256": digest,
                                   "token_offset": r["position"] - C4_PREFIX, "ids": [*r["ids"], r["target"]]})
            docs.add(doc)
            hosts.add(host)
            hashes.add(digest)
            if len(windows[split]) == n:
                break
        if len(windows[split]) != n:
            raise ValueError("Insufficient C4 TRAIN hosts distinct from prior arms")
    return windows


def freeze_data():
    path = REPORT / "training_windows.json"
    if path.exists():
        return trial.base.read(path)
    c4 = c4_documents()
    tokenizer = Tokenizer.from_file(str(trial.PARENT / "tokenizer.json"))
    pg, list_hash, count = pg_documents(tokenizer)
    windows = {s: pg[s] + c4[s] for s in ("fit", "check")}
    source_paths = (Path(__file__), Path("scripts/prepare_pg19.py"), trial.c4.SOURCE,
                    trial.c4.REPORT / "natural_fit_windows.json", peak.archived.archive.PG_ARCHIVE,
                    peak.archived.REPORT / "protocol.json", trial.REPORT / "protocol.json", peak.REPORT / "protocol.json",
                    trial.PARENT / "tokenizer.json")
    result = {"source_sha256": {str(p): trial.shared.sha256(p) for p in source_paths},
              "official_pg19_train_list": TRAIN_LIST, "official_pg19_train_list_sha256": list_hash,
              "official_pg19_train_list_count": count, "windows": windows}
    REPORT.mkdir(parents=True, exist_ok=True)
    trial.shared.save(path, result)
    print("Locked train windows", {k: len(v) for k, v in windows.items()}, flush=True)
    return result


if __name__ == "__main__":
    freeze_data()
