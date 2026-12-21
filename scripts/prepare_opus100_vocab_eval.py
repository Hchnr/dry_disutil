"""Prepare held-out multilingual OPUS-100 text independently of the WMT24++ diagnostic."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from drydistill.eval_data import sha256
from drydistill.single_probe import dump

REPO = "Helsinki-NLP/opus-100"
REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
PAIRS = {"ar": "ar-en", "hi": "en-hi", "ja": "en-ja", "ru": "en-ru", "zh": "en-zh"}
ROWS_PER_DOCUMENT = 8
DOCUMENTS = 128


def records(pair):
    relative = f"{pair}/test-00000-of-00001.parquet"
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{relative}"
    response = requests.get(url, timeout=(15, 75))
    response.raise_for_status()
    rows = pq.read_table(pa.BufferReader(response.content), columns=["translation"]).to_pylist()
    names = pair.split("-")
    seen, accepted = set(), []
    for i, row in enumerate(rows):
        texts = row["translation"]
        identity = tuple(texts[name].strip() for name in names)
        if not all(identity) or identity in seen:
            continue
        seen.add(identity)
        rank = hashlib.sha256(f"drydistill-opus100-tokenization-v1/{pair}/{i}".encode()).digest()
        accepted.append((rank, i, texts))
    selected = sorted(accepted)[:DOCUMENTS * ROWS_PER_DOCUMENT]
    if len(selected) != DOCUMENTS * ROWS_PER_DOCUMENT:
        raise ValueError(f"Insufficient usable held-out OPUS records for {pair}")
    chunks = [selected[i:i + ROWS_PER_DOCUMENT] for i in range(0, len(selected), ROWS_PER_DOCUMENT)]
    result = {language: [{"id": f"{pair}-{i:04d}", "text": "\n".join(row[2][language] for row in chunk)}
                         for i, chunk in enumerate(chunks)] for language in names}
    return pair, result, {"url": url, "sha256": hashlib.sha256(response.content).hexdigest(), "original_rows": len(rows),
                          "source_row_indices": [[item[1] for item in chunk] for chunk in chunks]}


def prepare(output):
    with ThreadPoolExecutor(len(PAIRS)) as executor:
        downloaded = list(executor.map(records, PAIRS.values()))
    results = {pair: block for pair, block, _ in downloaded}
    output.mkdir(parents=True, exist_ok=False)
    cohorts = {}
    for code, pair in {"en": PAIRS["zh"], **PAIRS}.items():
        path = output / f"{code}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results[pair][code]), encoding="utf-8")
        cohorts[code] = {"path": str(path), "sha256": sha256(path), "documents": DOCUMENTS, "pair": pair}
    dump(output / "manifest.json", {"repo": REPO, "revision": REVISION, "split": "test", "cohorts": cohorts,
         "rows_per_document": ROWS_PER_DOCUMENT, "selection": "Stable SHA256 ranks of source row indices after empty and exact-pair duplicate filtering. English is the English side of en-zh.",
         "sources": {pair: evidence for pair, _, evidence in downloaded}})
    print({code: details["documents"] for code, details in cohorts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/opus100_vocab_eval"))
    prepare(parser.parse_args().output)
