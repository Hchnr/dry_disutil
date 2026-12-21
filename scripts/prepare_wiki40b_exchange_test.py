"""Reserve fixed, unseen Wiki-40B test articles for multilingual replication."""

import argparse
import hashlib
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from drydistill.eval_data import read_jsonl
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

CONFIGS = {"en": "en", "ar": "ar", "hi": "hi", "ja": "ja", "ru": "ru", "zh": "zh-cn"}
MARKERS = re.compile(r"_START_(?:ARTICLE|SECTION|PARAGRAPH)_\s*|_NEWLINE_")
BYTE_LIMIT = 4096
REQUEST = "https://datasets-server.huggingface.co/rows"
DATASET = "google/wiki40b"


def records(config, offset, length):
    request = requests.get(REQUEST, params={"dataset": DATASET, "config": config, "split": "test",
                                          "offset": offset, "length": length}, timeout=(10, 60))
    request.raise_for_status()
    payload = request.json()
    expected = list(range(offset, min(offset + length, payload["num_rows_total"])))
    if [row["row_idx"] for row in payload["rows"]] != expected:
        raise ValueError("The Wiki-40B row API changed the requested indices")
    return payload, {"url": request.url, "sha256": hashlib.sha256(request.content).hexdigest(), "rows": len(expected)}


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def article(pieces):
    text = MARKERS.sub("\n", pieces)
    return "\n".join(s for part in text.splitlines() if (s := normalize(part)))


def locale(locale, config, forbidden):
    probe, _ = records(config, 0, 1)
    total = probe["num_rows_total"]
    starts = [total * x // 16 for x in range(1, 16, 2)]
    collected = [records(config, start, 80) for start in starts]
    seen, candidates = set(), []
    for block, _ in collected:
        for row in block["rows"]:
            data = row["row"]
            key = data["wikidata_id"]
            if not key or key in seen:
                continue
            snippet = article(data["text"]).encode()[:BYTE_LIMIT].decode("utf8", errors="ignore")
            comparable = normalize(snippet)
            if len(snippet.encode()) < 1024 or comparable in forbidden:
                continue
            seen.add(key)
            forbidden.add(comparable)
            rank = hashlib.sha256(f"drydistill/wiki40b/vocab-body-exchange/{locale}/{row['row_idx']}".encode()).digest()
            candidates.append((rank, row["row_idx"], key, data["version_id"], snippet))
    chosen = sorted(candidates)[:128]
    if len(chosen) != 128:
        raise ValueError(f"Only {len(chosen)} independent Wiki-40B articles in {locale}")
    rows = [{"id": f"wiki40b-{locale}-test-{i}", "text": text, "wikidata_id": key, "version_id": rev}
            for _, i, key, rev, text in chosen]
    return locale, rows, {"config": config, "official_split_rows": total, "eligible_in_windows": len(candidates),
                          "calls": [proof for _, proof in collected]}


def exclusions():
    seen = {name: set() for name in CONFIGS}
    roots = ("data/opus100_vocab_eval", "data/opus100_envelope_validation", "data/opus100_context_rebalanced_fresh",
             "data/wmt24pp_vocab_eval", "data/eval", "data/pg19", "data/compression_cross_domain",
             "data/query_frontier_confirmation", "data/olmo3_reserved_c4_hosts")
    for source in roots:
        for path in Path(source).glob("*.jsonl"):
            if source == "data/eval" and not path.name.startswith("wiki_"):
                continue
            language = "en" if source in roots[4:] else path.stem.split("_", 1)[0]
            if language not in seen:
                continue
            for row in read_jsonl(path):
                if "text" in row:
                    seen[language].add(normalize(row["text"].encode()[:BYTE_LIMIT].decode("utf8", errors="ignore")))
    return seen


def freeze(output):
    if output.exists():
        raise FileExistsError(output)
    guards = exclusions()
    with ThreadPoolExecutor(len(CONFIGS)) as executor:
        jobs = [executor.submit(locale, name, config, guards[name]) for name, config in CONFIGS.items()]
        selected = [job.result() for job in jobs]
    output.mkdir(parents=True, exist_ok=False)
    cohorts = {}
    for name, rows, proof in selected:
        file = output / f"{name}.jsonl"
        file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        cohorts[name] = {"path": str(file), "sha256": file_hash(file), "documents": len(rows), **proof}
    dump(output / "manifest.json", {"source": DATASET, "split": "test", "byte_limit": BYTE_LIMIT,
         "selection": "Eight fixed 80-row windows, middle of each test-set octile; hash-select 128 unique articles after exact text checks.",
         "holds_out_from_construction": True, "cohorts": cohorts, "script_sha256": file_hash(Path(__file__))})
    print({name: proof["eligible_in_windows"] for name, proof in cohorts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/wiki40b_body_exchange_test"))
    freeze(parser.parse_args().output)
