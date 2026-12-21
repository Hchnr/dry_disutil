"""Freeze a larger disjoint APPS cohort, publishing one deterministic prefix first."""

import argparse
import ast
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import prepare_olmo31_branch_supervision as original
from scripts.ifeval_run import sha, verify, write_json

REPORT = original.REPORT.with_name("branch_supervision_expansion")
REGISTRATION = REPORT / "registration.json"
PRIOR = original.REPORT / "cohorts.json"
PRIOR_SHA = "3d5380a250a73674011a75a17d162e558a593239971d117ebfe1e2f9464058c0"
SALT = "drydistill/olmo31-branch-supervision-apps-expansion-v1"
FIRST, FIT, DEV, BLIND, BUDGET = 192, 384, 64, 96, 16384
QUESTIONS = {"question", "problem", "prompt", "instruction"}
RECORD_HINTS = ("protocol", "lock", "plan", "selection", "manifest", "cohorts")


def read(path):
    return json.loads(path.read_text())


def questions(obj):
    if isinstance(obj, dict):
        for key, v in obj.items():
            if key in QUESTIONS and isinstance(v, str):
                yield v
            elif isinstance(v, (dict, list)):
                yield from questions(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from questions(v)


def url_key(url):
    p = urlsplit(url)
    host = p.netloc.lower().removeprefix("www.")
    path = p.path.rstrip("/").casefold()
    if host == "codewars.com":
        kata = re.search(r"/kata/([a-z0-9-]+)", path)
        if kata:
            path = f"/kata/{kata[1]}"
    if "leetcode." in host:
        problem = re.search(r"/problems/([a-z0-9-]+)", path)
        if problem:
            host = "leetcode.com"
            path = f"/problems/{problem[1]}"
    return host, path


def prior_sources():
    result = {
        original.HUMAN: [r["question"] for r in original.jsonl(original.HUMAN)],
        original.MBPP: [r["text"] for r in original.jsonl(original.MBPP)],
        original.LBPP: [
            r["instruction"] for r in pq.read_table(original.LBPP, columns=["instruction"]).to_pylist()
        ],
    }
    pool = {}
    for root in (Path("configs"), Path("reports/delta_geometry")):
        for p in sorted(root.rglob("*.json")):
            if REPORT in p.parents or not any(key in p.stem for key in RECORD_HINTS):
                continue
            raw = p.read_text()
            text_rows = list(questions(json.loads(raw)))
            ids = {int(x) for x in original.ID_PAT.findall(raw)}
            if text_rows or ids:
                result[p] = text_rows
                pool[p] = ids
    return result, pool


def freeze_sources():
    verify(original.SRC, original.SOURCE_SHA)
    verify(PRIOR, PRIOR_SHA)
    if REGISTRATION.exists():
        plan = read(REGISTRATION)
        for name, digest in plan["sources"].items():
            verify(Path(name), digest)
        meta = plan["history_catalog"]
        return ({Path(f): rows for f, rows in meta.items()}, set(plan["registered_apps_ids"]))
    sources, pool = prior_sources()
    blocked = set().union(*pool.values())
    files = (
        Path(__file__),
        Path(original.__file__),
        PRIOR,
        original.SRC,
        original.TOKENIZER,
        Path("src/drydistill/code_test.py"),
        Path("src/drydistill/_isolated_python.py"),
        *sources,
    )
    plan = {
        "seed": SALT,
        "split_targets": {"first_fit": FIRST, "fit": FIT, "dev": DEV, "blind": BLIND},
        "start_budget_prompt_tokens": BUDGET,
        "first_144_sha256": PRIOR_SHA,
        "budget_rule": "Fit prefix with the largest exact tokenizer prompt sum no greater than 16,384; no ceiling on discovery. "
        "Report prompt tokens only, separate from generated trajectories and additional teacher calls.",
        "ordering": "SHA-256 over the pinned salt and APPS ID. Require exact upstream subset, canonical short runnable "
        "reference and hidden author tests. The first 64 eligible cases are dev; the following 384 are fit, publishing "
        "first 192 without waiting for the second block; the following 96 are additional blind. Fit and dev never rerank. "
        "If source capacity is lower, report the number actually available without changing rules. No model outcomes read.",
        "criteria": "Reject first 144 IDs and canonical task URLs, full/raw and cleaned question matches and masked-number "
        "matches, or at least two common normalized 8-word groups. Apply the same checks against earlier registered "
        "questions and within the expansion. Canonical APPS references and official I/O must pass the existing isolated harness.",
        "source": {
            "path": str(original.SRC),
            "revision": original.REV,
            "sha256": original.SOURCE_SHA,
            "split": "train",
            "url": original.URL,
        },
        "sources": {str(f): sha(f) for f in sorted(set(files))},
        "history_catalog": {str(f): v for f, v in sources.items()},
        "registered_apps_ids": sorted(blocked),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REGISTRATION, plan)
    return sources, blocked


def aggregate(cases):
    p = [c["prompt_tokens"] for c in cases]
    q = [c["reference_completion_tokens"] for c in cases]
    return {
        "cases": len(p),
        "prompt_tokens": sum(p),
        "reference_completion_tokens": sum(q),
        "prompt_median": median(p) if p else None,
        "prompt_max": max(p, default=0),
        "reference_completion_max": max(q, default=0),
        "hidden_assertions": sum(len(c["tests"]) for c in cases),
    }


def budget_prefix(cases):
    count = 0
    used = 0
    for c in cases:
        if used + c["prompt_tokens"] > BUDGET:
            break
        count += 1
        used += c["prompt_tokens"]
    return {
        "questions": count,
        "prompt_tokens": used,
        "cap": BUDGET,
        "case_ids": [r["id"] for r in cases[:count]],
        "next_case_prompt_tokens": (cases[count]["prompt_tokens"] if count < len(cases) else None),
    }


def publish(name, fit, dev, blind, reasons, examined):
    cohort = REPORT / f"{name}.json"
    receipt = REPORT / (("first_receipt" if name == "cohorts_first" else "dataset_receipt") + ".json")
    p = {"schema_version": 1, "fit": fit, "dev": dev, "blind": blind}
    ids = [r["id"] for key in ("fit", "dev", "blind") for r in p[key]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate expansion ID")
    if cohort.exists():
        if read(cohort) != p:
            raise ValueError("Attempted to alter an already-published deterministic block")
    else:
        write_json(cohort, p)
    result = {
        "cohorts_sha256": sha(cohort),
        "registration_sha256": sha(REGISTRATION),
        "prior_cohorts_sha256": PRIOR_SHA,
        "reference_verified_before_publication": True,
        "metrics": {k: aggregate(p[k]) for k in ("fit", "dev", "blind")},
        "budgeted_fit_prefix": budget_prefix(fit),
        "examined_prelim_rows": examined,
        "screen_counts_so_far": dict(reasons),
        "scope": "Disjoint project fit/dev/blind within the official APPS training source. Pretraining exposure unknown. "
        "Checks only reference code and provenance; no model scores, model calls or generation.",
    }
    if not receipt.exists():
        write_json(receipt, result)
    else:
        verify(cohort, read(receipt)["cohorts_sha256"])
    print(
        "published",
        name,
        len(fit),
        len(dev),
        len(blind),
        sha(cohort),
        budget_prefix(fit)["prompt_tokens"],
        flush=True,
    )


def assemble():
    history, blocked = freeze_sources()
    past = read(PRIOR)
    prev = past["fit"] + past["blind"]
    prev_ids = {r["source"]["source_id"] for r in prev}
    old_urls = {url_key(r["source"]["problem_url"]) for r in prev}
    all_rows = original.jsonl(original.SRC)
    if len(all_rows) != 5000 or len({int(r["id"]) for r in all_rows}) != 5000:
        raise ValueError("The pinned train population changed")
    exact = {v for xs in history.values() for q in xs for v in original.aliases(q) if len(v) >= 5}
    source_questions = [r["question"] for r in all_rows if int(r["id"]) in prev_ids]
    if len(source_questions) != 144:
        raise ValueError("Cannot reconstruct every earlier original question")
    exact.update(v for q in source_questions for v in original.aliases(q) if len(v) >= 5)
    shapes = {original.shape(x) for x in exact}
    grams = set().union(*(original.grams(x) for x in exact))
    reasons = Counter()
    prelim = []
    for row in sorted(all_rows, key=lambda r: original.digest(f"{SALT}/candidate/{r['id']}")):
        i = int(row["id"])
        if i in prev_ids or url_key(row["url"]) in old_urls:
            reasons["old_144_identity"] += 1
        elif i in blocked:
            reasons["historical_registered_apps_id"] += 1
        elif row["difficulty"] != "introductory":
            reasons["other_difficulty"] += 1
        elif original.SECURITY.search(row["question"]):
            reasons["non_benign_problem_domain"] += 1
        elif any(
            original.equivalent_known(x, exact, shapes, grams) for x in original.aliases(row["question"])
        ):
            reasons["historical_or_previous_question_overlap"] += 1
        else:
            prelim.append(row)
    tokenizer = Tokenizer.from_file(str(original.TOKENIZER))
    found = []
    seen = {"url": set(), "q": set(), "shape": set(), "grams": set()}
    n = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for offset in range(0, len(prelim), 48):
            batch = prelim[offset : offset + 48]
            candidates = pool.map(lambda row: original.case_from(row, tokenizer), batch)
            for case, reason in candidates:
                n += 1
                if case is None:
                    reasons[reason] += 1
                    continue
                key = url_key(case["source"]["problem_url"])
                words = original.normalized(case["question"])
                if key in seen["url"] or original.equivalent_known(
                    words, seen["q"], seen["shape"], seen["grams"]
                ):
                    reasons["within_expansion_duplicate"] += 1
                    continue
                found.append(case)
                for k, v in (("url", key), ("q", words), ("shape", original.shape(words))):
                    seen[k].add(v)
                seen["grams"].update(original.grams(words))
                if len(found) == DEV + FIRST:
                    publish("cohorts_first", found[DEV:], found[:DEV], [], reasons, n)
                if len(found) == DEV + FIT + BLIND:
                    break
            print("strict eligible", len(found), "examined", n, flush=True)
            if len(found) == DEV + FIT + BLIND:
                break
    if len(found) < DEV + FIRST:
        raise ValueError(f"No first cohort met unchanged criteria, eligible {len(found)}")
    publish("cohorts", found[DEV : DEV + FIT], found[:DEV], found[DEV + FIT :], reasons, n)


def audit():
    final = REPORT / "cohorts.json"
    first = REPORT / "cohorts_first.json"
    data, block = read(final), read(first)
    verify(first, read(REPORT / "first_receipt.json")["cohorts_sha256"])
    verify(final, read(REPORT / "dataset_receipt.json")["cohorts_sha256"])
    if block["fit"] != data["fit"][:FIRST] or block["dev"] != data["dev"] or block["blind"]:
        raise ValueError("First published block disagrees with the larger frozen bank")
    old = read(PRIOR)
    previous = old["fit"] + old["blind"]
    prev_ids = {r["source"]["source_id"] for r in previous}
    prev_urls = {url_key(r["source"]["problem_url"]) for r in previous}
    prev_shapes = {original.shape(original.normalized(r["question"])) for r in previous}
    all_rows = data["fit"] + data["dev"] + data["blind"]
    ids = {r["source"]["source_id"] for r in all_rows}
    urls = {url_key(r["source"]["problem_url"]) for r in all_rows}
    if (
        len(ids) != len(all_rows)
        or len(urls) != len(all_rows)
        or ids & prev_ids
        or urls & prev_urls
        or any(original.shape(original.normalized(r["question"])) in prev_shapes for r in all_rows)
    ):
        raise ValueError("Found old or internal task overlap")
    source = {}
    with original.SRC.open() as f:
        for line in f:
            row = json.loads(line)
            if int(row["id"]) in ids:
                source[int(row["id"])] = row

    def confirm(case):
        meta = case["source"]
        row = source[meta["source_id"]]
        io = json.loads(row["input_output"])
        if (
            case["reference"] != case["prompt"] + case["reference_completion"]
            or original.digest(case["reference"]) != case["reference_sha256"]
            or original.digest(case["prompt"]) != case["prompt_sha256"]
            or original.serial_hash(case["tests"]) != case["tests_sha256"]
            or original.digest(json.loads(row["solutions"])[meta["upstream_solution_index"]])
            != meta["upstream_solution_sha256"]
        ):
            raise ValueError(f"Reference provenance mismatch {case['id']}")
        for i, test in zip(meta["official_test_indices_zero_based"], case["tests"], strict=True):
            tree = ast.parse(test)
            call = tree.body[0].value
            allowed = ast.literal_eval(tree.body[-1].test.comparators[0])
            expected = io["outputs"][i]
            if (
                call.func.id != io["fn_name"]
                or [ast.literal_eval(a) for a in call.args] != io["inputs"][i]
                or i < 2
                or allowed[0] != expected
                or (len(allowed) > 1 and not (len(expected) == 1 and allowed[1] == expected[0]))
                or test in case["prompt"]
            ):
                raise ValueError(f"Mismatch in official hidden I/O {case['id']}/{i}")
        return case["id"], check(case["reference"], case["tests"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        status = dict(pool.map(confirm, all_rows))
    if set(status.values()) != {"pass"}:
        raise ValueError({k: v for k, v in status.items() if v != "pass"})
    write_json(
        REPORT / "reference_replay.json",
        {
            "cohorts_sha256": sha(final),
            "first_cohorts_sha256": sha(first),
            "first_144_sha256": PRIOR_SHA,
            "preserved_exact_first_block": True,
            "old_id_url_and_masked_question_duplicates": 0,
            "official_hidden_assertions": sum(len(r["tests"]) for r in all_rows),
            "exact_reference_verdicts": status,
        },
    )
    print("Verified official provenance and execution", len(status), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("assemble", "audit"))
    args = parser.parse_args()
    (assemble if args.stage == "assemble" else audit)()
