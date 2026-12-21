"""Score the registered FFN/ASCII reallocation on disjoint OPUS-100 source rows."""

import argparse
import hashlib
import json
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from olmo_bpe_weight_trim import compare, source_plan
from report_query_frontier import save as save_table
from score_olmo_wmt_bpe import evaluate
from seal_olmo_bpe_semantic_guard import require_local_pass

from drydistill.eval_data import read_jsonl
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def normalized_sentence(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def official_rows(entry):
    response = requests.get(entry["url"], timeout=(15, 75))
    response.raise_for_status()
    observed = hashlib.sha256(response.content).hexdigest()
    if observed != entry["sha256"]:
        raise ValueError("The pinned official OPUS-100 parquet changed")
    data = pq.read_table(pa.BufferReader(response.content), columns=["translation"]).to_pylist()
    if len(data) != entry["original_rows"]:
        raise ValueError("The official OPUS-100 row count changed")
    return [row["translation"] for row in data]


def prepare_data(spec):
    original = Path(spec["legacy_manifest"])
    if file_hash(original) != spec["legacy_manifest_sha256"]:
        raise ValueError("The legacy held-out OPUS provenance changed")
    old = json.loads(original.read_text())
    if old["revision"] != spec["dataset_revision"] or old["split"] != "test":
        raise ValueError("Unexpected OPUS-100 origin")
    output = Path(spec["output"])
    if output.exists():
        raise ValueError("Use a new directory for the fresh test set")
    pairs = old["sources"]
    with ThreadPoolExecutor(len(pairs)) as executor:
        original_rows = dict(zip(pairs, executor.map(official_rows, pairs.values()), strict=True))
    old_groups = {pair: detail["source_row_indices"] for pair, detail in pairs.items()}
    old_ids = {pair: {index for group in groups for index in group} for pair, groups in old_groups.items()}
    excluded_text = {language: set() for language in old["cohorts"]}
    for pair, indices in old_ids.items():
        for index in indices:
            for language, text in original_rows[pair][index].items():
                excluded_text[language].add(normalized_sentence(text))
    for language, cohort in old["cohorts"].items():
        path, pair = Path(cohort["path"]), cohort["pair"]
        archived = list(read_jsonl(path))
        if file_hash(path) != cohort["sha256"] or len(archived) != len(old_groups[pair]):
            raise ValueError(f"The original cohort changed for {language}")
        for row, indices in zip(archived, old_groups[pair], strict=True):
            if row["text"] != "\n".join(original_rows[pair][i][language] for i in indices):
                raise ValueError(f"The old cohort cannot be traced to its official originals: {language}")

    max_group = old["rows_per_document"]
    new_groups, new_provenance = {}, {}
    for pair, rows in original_rows.items():
        languages = pair.split("-")
        already = {language: set() for language in languages}
        accepted = []
        excluded_legacy = excluded_duplicates = empty = 0
        for index, row in enumerate(rows):
            if index in old_ids[pair]:
                continue
            values = {language: normalized_sentence(row[language]) for language in languages}
            if not all(values.values()):
                empty += 1
                continue
            if any(text in excluded_text[language] for language, text in values.items()):
                excluded_legacy += 1
                continue
            if any(text in already[language] for language, text in values.items()):
                excluded_duplicates += 1
                continue
            for language, text in values.items():
                already[language].add(text)
            priority = hashlib.sha256(f"drydistill-opus100-context-rebalanced-fresh-v1/{pair}/{index}".encode()).digest()
            accepted.append((priority, index))
        ordered = [i for _, i in sorted(accepted)]
        usable = len(ordered) // max_group * max_group
        groups = [ordered[i:i + max_group] for i in range(0, usable, max_group)]
        if not groups or set(ordered[:usable]) & old_ids[pair]:
            raise ValueError(f"The fresh OPUS-100 source rows overlap or are empty: {pair}")
        new_groups[pair] = groups
        new_provenance[pair] = {
            "official_source_sha256": pairs[pair]["sha256"], "source_url": pairs[pair]["url"],
            "legacy_source_indices_excluded": len(old_ids[pair]), "legacy_normalized_text_excluded": excluded_legacy,
            "new_normalized_duplicates_excluded": excluded_duplicates, "empty_excluded": empty,
            "unpaired_tail_excluded": len(ordered) - usable, "source_row_indices": groups,
        }

    output.mkdir(parents=True)
    cohorts = {}
    for language, archived in old["cohorts"].items():
        pair = archived["pair"]
        target = output / f"{language}.jsonl"
        docs = [{"id": f"{pair}-fresh-{number:04d}",
                 "text": "\n".join(original_rows[pair][i][language] for i in group)}
                for number, group in enumerate(new_groups[pair])]
        target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in docs), encoding="utf-8")
        cohorts[language] = {"path": str(target), "sha256": file_hash(target), "documents": len(docs), "pair": pair}
    provenance = {"legacy_manifest": str(original), "legacy_manifest_sha256": file_hash(original),
                  "revision": old["revision"], "rows_per_document": max_group, "cohorts": cohorts,
                  "source_row_and_same_language_content_overlap_with_legacy": 0, "sources": new_provenance}
    dump(output / "manifest.json", provenance)
    return output / "manifest.json", provenance


def freeze(registration):
    trial = source_plan(registration)
    require_local_pass(registration.parent, trial["admission"]["legacy_development_requires"])
    out = registration.parent / "fresh_opus"
    if out.exists():
        raise ValueError("The fresh test was already sealed")
    legacy = registration.parent / "opus100" / "plan.json"
    template = source_plan(legacy)
    original_root = Path(trial["ranking_registration"]).parent
    context = source_plan(original_root / "opus100" / "plan.json")["models"]["ascii"]
    archive, metadata = prepare_data(trial["fresh_opus"])
    out.mkdir()
    dump(out / "sampling_manifest.json", metadata)
    hashes = {str(path): file_hash(path) for path in
              (registration, archive, out / "sampling_manifest.json", Path(__file__).resolve(),
               *(registration.parent / stage / file for stage in ("development", "opus100")
                 for file in ("plan.json", "decision.json")), original_root / "original_outcome.json")}
    hashes.update({entry["path"]: entry["sha256"] for entry in metadata["cohorts"].values()})
    protocol = {key: template[key] for key in ("byte_limit", "context", "tokens_per_batch")}
    protocol.update({"corpora": metadata["cohorts"],
                     "models": {**{arm: template["models"][arm] for arm in ("teacher", "ascii")}, "context16384": context},
                     "admission_max_dense_upper_percent": trial["admission"]["fresh_only_against_dense_upper_percent"],
                     "checksums": {**hashes, **{key: value for key, value in template["checksums"].items()
                                                if key.startswith(("src/", "scripts/"))}}})
    dump(out / "plan.json", protocol)
    print(out / "plan.json", file_hash(out / "plan.json"),
          {key: value["documents"] for key, value in metadata["cohorts"].items()}, flush=True)


def summarize(plan_path, plan):
    output = plan_path.parent
    runs = {name: json.loads((output / f"{name}.json").read_text()) for name in plan["models"]}
    if any(run["plan_sha256"] != file_hash(plan_path) for run in runs.values()):
        raise ValueError("Fresh-phase score axes differ from the frozen protocol")
    pairs = (("context16384", "teacher"), ("ascii", "teacher"), ("ascii", "context16384"))
    rows, docs = [], []
    for language in plan["corpora"]:
        for arm, ref in pairs:
            a, b = (runs[name]["corpora"][language] for name in (arm, ref))
            bpb, delta, lower, upper = compare(a, b)
            rows.append({"cohort": language, "name": arm, "reference": ref, "documents": len(a),
                         "bits_per_byte": bpb, "change_percent": delta, "lower": lower, "upper": upper,
                         "tokens": sum(row["tokens"] for row in a), "reference_tokens": sum(row["tokens"] for row in b),
                         "changed_from_original": sum(row["changed"] for row in a)})
            print(language, arm, ref, delta, lower, upper, flush=True)
        docs.extend({"cohort": language, "name": name, **row}
                    for name, run in runs.items() for row in run["corpora"][language])
    save_table(output / "summary.csv", rows)
    save_table(output / "per_document.csv", docs)
    admitted = all(row["upper"] <= plan["admission_max_dense_upper_percent"]
                   for row in rows if (row["name"], row["reference"]) == ("ascii", "teacher"))
    dump(output / "decision.json", {"plan_sha256": file_hash(plan_path), "fresh_joint_admitted": admitted,
                                   "older_context_protocol_reopened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", "summarize"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--arm", choices=("teacher", "ascii", "context16384"))
    parser.add_argument("--device", choices=("cuda:2",), default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.plan)
    elif args.action == "score":
        if not args.arm:
            parser.error("--arm is required for score")
        evaluate(args, source_plan(args.plan))
    else:
        summarize(args.plan, source_plan(args.plan))
