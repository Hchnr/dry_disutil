"""Freeze the fresh OPUS validation split and the fixed English replication."""

import argparse
import hashlib
import json
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import source_plan
from prepare_opus100_vocab_eval import PAIRS, REPO, REVISION

from drydistill.eval_data import read_jsonl
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ROOT = Path("reports/query_compact/olmo3_bpe_context_envelope")
REFERENCE = Path("reports/query_compact/olmo3_bpe_visibility/context_rebalanced")
OUTPUT = Path("data/opus100_envelope_validation")


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def fetch(pair, split):
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{pair}/{split}-00000-of-00001.parquet"
    response = requests.get(url, timeout=(15, 90))
    response.raise_for_status()
    rows = pq.read_table(pa.BufferReader(response.content), columns=["translation"]).to_pylist()
    return rows, {"url": url, "sha256": hashlib.sha256(response.content).hexdigest(), "rows": len(rows)}


def opus_dataset():
    if (OUTPUT / "manifest.json").exists():
        return read_json(OUTPUT / "manifest.json")
    pairs = list(PAIRS.values())
    with ThreadPoolExecutor(10) as executor:
        files = {(pair, split): executor.submit(fetch, pair, split)
                 for pair in pairs for split in ("test", "validation")}
        sources = {key: task.result() for key, task in files.items()}
    forbidden = {}
    for pair in pairs:
        for row in sources[pair, "test"][0]:
            for locale, text in row["translation"].items():
                forbidden.setdefault(locale, set()).add(normalized(text))
    wmt = Path("data/wmt24pp_vocab_eval")
    for locale in ("en", *PAIRS):
        for path in (wmt / f"{locale}.jsonl", *sorted(wmt.glob(f"{locale}_*.jsonl"))):
            if not path.is_file():
                continue
            for item in read_jsonl(path):
                forbidden[locale].update(normalized(line) for line in item["text"].splitlines())
    selected, seen = {}, {locale: set() for locale in forbidden}
    for pair in pairs:
        candidates = []
        languages = pair.split("-")
        for index, row in enumerate(sources[pair, "validation"][0]):
            texts = {key: normalized(row["translation"][key]) for key in languages}
            if any(not value or value in forbidden[key] or value in seen[key] for key, value in texts.items()):
                continue
            for key, value in texts.items():
                seen[key].add(value)
            rank = hashlib.sha256(f"drydistill/envelope/opus-validation/v1/{pair}/{index}".encode()).digest()
            candidates.append((rank, index, texts))
        ordered = sorted(candidates)
        groups = [ordered[i:i + 8] for i in range(0, len(ordered) - 7, 8)]
        selected[pair] = (groups, len(ordered) - 8 * len(groups))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    cohorts = {}
    for locale, pair in {"en": PAIRS["zh"], **PAIRS}.items():
        groups, carry = selected[pair]
        path = OUTPUT / f"{locale}.jsonl"
        rows = [{"id": f"{pair}-validation-{i:04}", "text": "\n".join(row[2][locale] for row in group)}
                for i, group in enumerate(groups)]
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        cohorts[locale] = {"path": str(path), "documents": len(rows), "sha256": file_hash(path), "pair": pair,
                           "source_rows": [[entry[1] for entry in group] for group in groups], "leftover": carry}
    result = {"repo": REPO, "revision": REVISION, "split": "validation", "cohorts": cohorts,
              "sources": {f"{pair}/{split}": evidence for (pair, split), (_, evidence) in sources.items()}}
    dump(OUTPUT / "manifest.json", result)
    return result


def seal(stage):
    development_path = ROOT / "development/plan.json"
    decision_path = ROOT / "development/decision.json"
    decision = read_json(decision_path)
    development = source_plan(development_path)
    if not decision["passed_against_dense"] or decision["plan_sha256"] != file_hash(development_path):
        raise ValueError("The candidate did not qualify on the prespecified development sets")
    candidate = development["models"]["ascii"]
    refs = {str(path): file_hash(path) for path in (development_path, decision_path, Path(__file__))}
    if stage == "opus_validation":
        corpus = opus_dataset()
        reference_path = REFERENCE / "fresh_opus/plan.json"
        template = source_plan(reference_path)
        files = {locale: {k: row[k] for k in ("path", "documents")} for locale, row in corpus["cohorts"].items()}
        refs[str(OUTPUT / "manifest.json")] = file_hash(OUTPUT / "manifest.json")
        for row in corpus["cohorts"].values():
            refs[row["path"]] = row["sha256"]
        protocol = {"corpora": files, "models": {"teacher": template["models"]["teacher"],
                                                 "anchor": template["models"]["ascii"], "ascii": candidate},
                    "pairs": [["ascii", "teacher"], ["ascii", "anchor"]]}
        protocol.update({key: template[key] for key in ("byte_limit", "context", "tokens_per_batch")})
    else:
        reference_path = REFERENCE / "english_holdout/plan.json"
        template = source_plan(reference_path)
        protocol = {key: template[key] for key in ("corpora", "byte_limit", "context", "tokens_per_batch")}
        protocol.update(models={"teacher": template["models"]["teacher"], "ascii": candidate},
                        pairs=[["ascii", "teacher"], ["ascii", "anchor"]],
                        cached_scores={"teacher": template["cached_scores"]["teacher"],
                                       "anchor": {"path": str(reference_path.parent / "per_document.csv"), "name": "ascii"}})
        for cache in protocol["cached_scores"].values():
            refs[cache["path"]] = file_hash(Path(cache["path"]))
    compact = (reference_path, Path("scripts/score_olmo_ascii_bpe.py"), Path("scripts/score_olmo_wmt_bpe.py"))
    refs.update({str(path): file_hash(path) for path in compact})
    protocol["checksums"] = refs
    out = ROOT / stage / "plan.json"
    if out.exists() and read_json(out) != protocol:
        raise ValueError("A holdout was already locked under a different protocol")
    if not out.exists():
        dump(out, protocol)
    print(out, file_hash(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("opus_validation", "english_holdout"))
    seal(parser.parse_args().stage)
