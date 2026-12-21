"""Recover native UTF-8 from serialized bytes in the already frozen Wiki-40B records."""

import argparse
import ast
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from audit_olmo_bpe_vocab_body_mask_choices import ROOT, admitted
from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import compare, source_plan
from prepare_wiki40b_exchange_test import article
from report_olmo_bpe_vocab_body_channel_swaps import save_union
from score_olmo_bpe_vocab_body_exchange import WIKI, write_lock

from drydistill.eval_data import read_jsonl
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

DATA = Path("data/wiki40b_body_exchange_native_utf8")
REFERENCE = Path("reports/query_compact/olmo3_bpe_visibility/context_rebalanced")


def fetch(proof):
    error = None
    for attempt in range(3):
        try:
            response = requests.get(proof["url"], timeout=(8, 35))
            response.raise_for_status()
        except requests.RequestException as exc:
            error = exc
            time.sleep(attempt + 1)
            continue
        if hashlib.sha256(response.content).hexdigest() != proof["sha256"]:
            raise ValueError("The already locked raw Wiki-40B API response changed")
        return response.json()["rows"]
    raise RuntimeError("Could not restore a locked Wiki-40B source window") from error


def restore(text):
    """Only parse a Python bytes literal when the mirror stored a bytes representation."""
    if text.startswith(("b'", 'b"')):
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return text, False
        if type(value) is bytes:
            return value.decode("utf-8", errors="strict"), True
    return text, False


def restore_dataset():
    manifest = DATA / "manifest.json"
    if manifest.exists():
        return read_json(manifest)
    original = read_json(WIKI)
    cohorts = original["cohorts"]
    with ThreadPoolExecutor(12) as work:
        pending = {name: [work.submit(fetch, proof) for proof in spec["calls"]] for name, spec in cohorts.items()}
        records = {name: {row["row_idx"]: row["row"] for job in jobs for row in job.result()}
                   for name, jobs in pending.items()}
    DATA.mkdir(parents=True, exist_ok=False)
    result = {"source_manifest_sha256": file_hash(WIKI), "byte_limit": original["byte_limit"], "cohorts": {}}
    for name, spec in cohorts.items():
        raw = Path(spec["path"])
        if file_hash(raw) != spec["sha256"]:
            raise ValueError("The original independent articles changed")
        converted, count, raw_tokens = [], 0, 0
        for row in read_jsonl(raw):
            index = int(row["id"].rsplit("-", 1)[1])
            source = records[name][index]
            if (source["wikidata_id"], source["version_id"]) != (row["wikidata_id"], row["version_id"]):
                raise ValueError("The same selected articles and versions are required")
            text, is_literal = restore(source["text"])
            clipped = article(text).encode("utf-8")[:original["byte_limit"]].decode("utf-8", errors="ignore")
            if not clipped or (not is_literal and clipped != row["text"]):
                raise ValueError("An already native article changed under UTF-8 recovery")
            count += int(is_literal)
            raw_tokens += len(row["text"].encode())
            converted.append(row | {"text": clipped})
        path = DATA / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in converted))
        result["cohorts"][name] = {"path": str(path), "sha256": file_hash(path), "documents": len(converted),
                                   "recovered_bytes_literals": count, "original_bytes": raw_tokens,
                                   "utf8_bytes": sum(len(row["text"].encode()) for row in converted),
                                   "unchanged": not count}
    dump(manifest, result)
    return result


def freeze():
    corpus = restore_dataset()
    original = ROOT / "plan.json"
    plan = source_plan(original)
    selected = {locale: {k: value[k] for k in ("path", "documents")} for locale, value in corpus["cohorts"].items()
                if not value["unchanged"]}
    manifest = DATA / "manifest.json"
    checks = {str(p): file_hash(p) for p in (original, manifest, Path(__file__), WIKI,
                                             Path("scripts/score_olmo_wmt_bpe.py"))}
    for locale, proof in corpus["cohorts"].items():
        checks[proof["path"]] = proof["sha256"]
        if locale not in selected and proof["sha256"] != file_hash(Path(plan["corpora"][locale]["path"])):
            raise ValueError("Unchanged locales must be byte-identical with the original selection")
    for name in ("ascii", "teacher", "anchor"):
        raw = ROOT / f"{name}.json"
        checks[str(raw)] = file_hash(raw)
    path = ROOT / "restored_utf8/plan.json"
    write_lock(path, {k: plan[k] for k in ("models", "byte_limit", "context", "tokens_per_batch")} | {
        "checksums": checks, "corpora": selected, "unchanged_cache_plan_sha256": file_hash(original),
        "pairs": plan["pairs"], "scope": "Same frozen articles and weights; undo an upstream bytes-label representation before clipping."})
    print(path, list(selected), flush=True)


def report():
    out = ROOT / "restored_utf8"
    plan = source_plan(out / "plan.json")
    samples = read_json(DATA / "manifest.json")
    variants = {}
    for name in plan["models"]:
        raw = read_json(ROOT / f"{name}.json")
        repaired = read_json(out / f"{name}.json")
        if (repaired["plan_sha256"] != file_hash(out / "plan.json")
                or raw["plan_sha256"] != plan["unchanged_cache_plan_sha256"]):
            raise ValueError("The original and restored comparisons must use their respective frozen bytes")
        variants[name] = raw["corpora"] | repaired["corpora"]
    rows, documents = [], []
    for name, spec in samples["cohorts"].items():
        for label, groups in variants.items():
            documents.extend({"cohort": name, "arm": label, **row} for row in groups[name])
        for model, teacher in plan["pairs"]:
            current, reference = (variants[arm][name] for arm in (model, teacher))
            bpb, change, low, high = compare(current, reference)
            rows.append({"cohort": name, "name": model, "reference": teacher, "bpb": bpb,
                         "change_percent": change, "lower": low, "upper": high, "documents": spec["documents"],
                         "target_tokens": sum(r["tokens"] for r in current),
                         "reference_tokens": sum(r["tokens"] for r in reference),
                         "cache_reused_after_byte_identity": spec["unchanged"]})
            print(name, model, teacher, change, low, high, flush=True)
    save_union(out / "summary.csv", rows)
    save_union(out / "per_document.csv", documents)
    upper = {r["cohort"]: r["upper"] for r in rows if (r["name"], r["reference"]) == ("ascii", "teacher")}
    dump(out / "decision.json", {"frozen_plan_sha256": file_hash(out / "plan.json"), "upper95_bpB_percent": upper,
         "passes_all_native_utf8": max(upper.values()) <= 2.0, "raw_original_result_sha256": file_hash(ROOT / "decision.json")})


def english():
    candidate, refs = admitted()
    reference = REFERENCE / "english_holdout/plan.json"
    known = source_plan(reference)
    cached = {"teacher": known["cached_scores"]["teacher"],
              "anchor": {"path": str(reference.parent / "per_document.csv"), "name": "ascii"}}
    evidence = (reference, Path(__file__), *(Path(item["path"]) for item in cached.values()))
    checks = refs | {str(path): file_hash(path) for path in evidence}
    plan = {key: known[key] for key in ("corpora", "byte_limit", "context", "tokens_per_batch")}
    plan.update(models={"teacher": known["models"]["teacher"], "ascii": candidate},
                pairs=[["ascii", "teacher"], ["ascii", "anchor"]], cached_scores=cached, checksums=checks)
    write_lock(ROOT / "english_holdout/plan.json", plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report", "english"))
    args = parser.parse_args()
    {"freeze": freeze, "report": report, "english": english}[args.action]()
