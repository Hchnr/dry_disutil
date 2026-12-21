"""Freeze parallel, document-level WMT24++ snippets for tokenizer diagnostics."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from drydistill.eval_data import sha256
from drydistill.single_probe import dump

REPO = "google/wmt24pp"
REVISION = "fd7405c06494bc66a57b25f55d217a72f96e60dc"
TARGETS = ("zh_CN", "ja_JP", "hi_IN", "ar_SA", "ru_RU")


def read_parallel(locale):
    name = f"en-{locale}.jsonl"
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
    response = requests.get(url, timeout=(15, 75))
    response.raise_for_status()
    lines = [json.loads(line) for line in response.content.splitlines() if line.strip()]
    selected = {}
    for record in lines:
        key = record["document_id"], record["segment_id"]
        if key in selected:
            raise ValueError(f"Duplicate segment in {locale}: {key}")
        if (record["domain"] != "canary" and not record["is_bad_source"]
                and record["source"].strip() and record["target"].strip()):
            selected[key] = record
    return locale, selected, {"url": url, "sha256": hashlib.sha256(response.content).hexdigest(), "all_segments": len(lines)}


def prepare(output):
    with ThreadPoolExecutor(len(TARGETS)) as executor:
        downloaded = list(executor.map(read_parallel, TARGETS))
    by_locale = {locale: records for locale, records, _ in downloaded}
    reference = by_locale[TARGETS[0]]
    shared = set.intersection(*(set(data) for data in by_locale.values()))
    docs = defaultdict(list)
    for key in sorted(shared):
        original = reference[key]
        if all((rows[key]["source"], rows[key]["domain"]) == (original["source"], original["domain"])
               for rows in by_locale.values()):
            docs[key[0]].append(key)
    if len(docs) < 100:
        raise ValueError("Insufficient aligned non-canary documents")
    output.mkdir(parents=True, exist_ok=False)
    cohorts = {}
    for locale in ("en", *TARGETS):
        source = reference if locale == "en" else by_locale[locale]
        field = "source" if locale == "en" else "target"
        rows = [{"id": str(doc), "text": "\n".join(source[key][field] for key in keys)}
                for doc, keys in sorted(docs.items())]
        path = output / f"{locale}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        cohorts[locale] = {"path": str(path), "sha256": sha256(path), "documents": len(rows)}
    dump(output / "manifest.json", {"repo": REPO, "revision": REVISION, "license": "Apache-2.0",
         "segments": sum(map(len, docs.values())), "cohorts": cohorts,
         "selection": "Common good-source non-canary segments, with exactly matching original text and domain, grouped by document_id and sorted by segment_id.",
         "sources": {locale: receipt for locale, _, receipt in downloaded}})
    print(len(docs), sum(map(len, docs.values())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/wmt24pp_vocab_eval"))
    prepare(parser.parse_args().output)
