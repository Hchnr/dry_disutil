"""Confirm the fixed full-basis correction with newly disjoint texts and historical checks."""

import argparse
import csv
import gc
import gzip
import json
from collections import defaultdict
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from score_qwen15b_basis_anchored_context import ARM, OLD, REPORT, STRONG, WORK, model_for, read, sha256
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_split_tail_directions import (
    ALLOCATION, EXCHANGE, FIRST, PAIRS, REPORT as PREVIOUS, TEACHER, WINDOW,
    archived_lines, known_lines, normalize, old_training, previous_eval, token_hash,
)
from score_qwen15b_anchored_ffn import host, old_c4_hosts_and_texts
from tokenizers import Tokenizer

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows


OUT = REPORT / "strict_confirmation"
FRESH_PER_LANG = 72
FRESH_C4_DOCS = 128
SALT = "qwen128-anchored-context-confirm-v1"


def known_host_records(item):
    if isinstance(item, dict):
        if isinstance(item.get("host"), str):
            yield item
        for child in item.values():
            yield from known_host_records(child)
    if isinstance(item, list):
        for child in item:
            yield from known_host_records(child)


def c4_data(tokenizer, previous):
    blocked, text_hashes, refs = old_c4_hosts_and_texts()
    for path in sorted(PREVIOUS.parent.glob("*/plan.json")):
        if path.parent == REPORT:
            continue
        old = list(known_host_records(read(path)))
        if not old:
            continue
        refs[str(path)] = sha256(path)
        blocked.update(r["host"] for r in old)
        text_hashes.update(r.get("text_sha256") or r.get("source_text_sha256") for r in old)
    spec = previous["fresh_c4"]
    file = Path(spec["path"])
    if sha256(file) != spec["sha256"]:
        raise ValueError("Changed the pinned C4 shard")
    prior_hosts, prior_texts = set(blocked), set(text_hashes)
    notes, docs = [], []
    with gzip.open(file, "rt", encoding="utf8") as stream:
        order = sorted(enumerate(stream), key=lambda row: digest(f"{SALT}/c4/{row[0]}".encode()).digest())
    for i, data in order:
        row = json.loads(data)
        domain = host(row)
        text_hash = digest(row["text"].strip().encode()).hexdigest()
        if not domain or domain in blocked or text_hash in text_hashes:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) < 1024:
            continue
        name = f"c4-anchored-context-07-{i:06d}"
        notes.append({"id": name, "host": domain, "text_sha256": text_hash, "targets": len(ids) - 1,
                      "token_sha256": token_hash(ids)})
        docs.append((name, ids))
        blocked.add(domain)
        text_hashes.add(text_hash)
        if len(docs) == FRESH_C4_DOCS:
            break
    if len(docs) != FRESH_C4_DOCS:
        raise ValueError("Insufficient independent C4 hosts at the frozen minimum length")
    if any(r["host"] in prior_hosts or r["text_sha256"] in prior_texts for r in notes):
        raise ValueError("Shared C4 host or text")
    return docs, {"path": str(file), "sha256": spec["sha256"], "excluded_hosts": len(prior_hosts),
                  "old_host_and_text_overlap": 0, "records": notes, "references": refs}


def language_data(tokenizer, previous):
    allocation = read(ALLOCATION / "plan.json")
    first = read(FIRST / "plan.json")
    manifest = Path(allocation["fresh_language"]["official_manifest"])
    manifest_first = Path(first["fresh_languages"]["manifest"])
    now, used_now, used_ids = previous_eval(allocation["fresh_language"], tokenizer, True)
    old, used_old, _ = previous_eval(first["fresh_languages"], tokenizer, False)
    training = archived_lines(manifest, "fit_only", True)
    pool = archived_lines(manifest, "independent_evaluation", True)
    blocked, files = known_lines(old_training(read(EXCHANGE / "plan.json"), tokenizer), tokenizer)
    blocked |= used_now | used_old
    blocked.update(normalize(text) for pair in training.values() for sides in pair.values() for text in sides.values())
    prior_split, archived = {}, {}
    for lang, group in previous["fresh_language"]["languages"].items():
        pair = PAIRS[lang]
        docs = []
        for row in group["rows"]:
            ids = row["source_rows"]
            texts = [pool[pair][i][lang].strip() for i in ids]
            prefix = tokenizer.encode("\n".join(texts), add_special_tokens=False).ids[:512]
            if token_hash(prefix) != row["token_sha256"]:
                raise ValueError("Previous split-language tokens changed")
            blocked.update(normalize(t) for t in texts)
            used_ids[pair].update(ids)
            docs.append((row["name"], prefix))
        prior_split[lang] = docs
    fresh = {}
    all_chosen = set()
    for lang, pair in PAIRS.items():
        docs, rows, group = [], [], []
        sorted_pool = sorted(pool[pair], key=lambda i: digest(f"{SALT}/opus/{pair}/{i}".encode()).digest())
        for i in sorted_pool:
            text = pool[pair][i][lang].strip()
            clean = normalize(text)
            if i in used_ids[pair] or clean in blocked or clean in all_chosen or len(clean) < 8:
                continue
            all_chosen.add(clean)
            group.append((i, text, clean))
            if len(group) < 4:
                continue
            ids = tokenizer.encode("\n".join(r[1] for r in group), add_special_tokens=False).ids[:512]
            if len(ids) >= 32:
                name = f"qwen-anchored-context-opus-{lang}-{len(docs):03d}"
                rows.append({"id": name, "source_rows": [r[0] for r in group], "targets": len(ids) - 1,
                             "token_sha256": token_hash(ids), "normalized_sha256": [digest(r[2].encode()).hexdigest() for r in group]})
                docs.append((name, ids))
            group = []
            if len(docs) == FRESH_PER_LANG:
                break
        if len(docs) != FRESH_PER_LANG:
            raise ValueError(f"Independent OPUS exhaustion at {lang}: {len(docs)} documents")
        archived[lang] = rows
        fresh[lang] = docs
    if all_chosen & blocked:
        raise ValueError("OPUS training/history text overlap")
    for lang, docs in archived.items():
        if any(i in used_ids[PAIRS[lang]] for row in docs for i in row["source_rows"]):
            raise ValueError("OPUS study-history source row overlap")
    refs = [*files, manifest, manifest_first, *[Path(x["file"]) for x in read(manifest)["files"]],
            *[Path(x["path"]) for x in read(manifest_first)["raw_future_evaluation_only"]]]
    return fresh, now, old, prior_split, {"selected": archived, "blocked_normalized_texts": len(blocked),
        "normalized_text_overlap": 0, "language_pair_source_row_overlap": 0, "references": {str(f): sha256(f) for f in refs}}


def prepare():
    parent, candidate = read(REPORT / "plan.json"), read(REPORT / "construction.json")
    old_check = read(REPORT / "old_hard_c4/completion.json")
    previous = read(PREVIOUS / "plan.json")
    if (candidate["plan_sha256"] != sha256(REPORT / "plan.json")
            or not old_check["literal_old_c4_teacher_upper_at_most_two"] or not old_check["beats_old_equal_parameter_anchor"]
            or old_check["summary_sha256"] != sha256(REPORT / "old_hard_c4/summary.csv")):
        raise ValueError("The exact fixed candidate did not advance from the preliminary check")
    tokenizer = Tokenizer.from_file(str(Path(parent["source"]) / "tokenizer.json"))
    c4, c4_details = c4_data(tokenizer, previous)
    languages, now, old, split, languages_details = language_data(tokenizer, previous)
    original = fixed_inputs(previous["factorial_inputs"])
    original.pop("blind_c4")
    prepare_batch = lambda rows, n: list(batches([sample for name, ids in rows for sample in wiki_windows(name, ids, n)],
                                                   SETTINGS["tokens_per_batch"]))
    primary = {"fresh_c4": prepare_batch(c4, WINDOW),
               **{f"fresh_{lang}": prepare_batch(rows, 512) for lang, rows in languages.items()}}
    sensitivity = {f"old_{lang}": rows for lang, rows in original.items()}
    for prefix, docs in (("now", now), ("new", old), ("split", split)):
        sensitivity.update({f"{prefix}_{lang}": prepare_batch(rows, 512) for lang, rows in docs.items()})
    raw = PREVIOUS / "confirmation/per_document.csv"
    refs = (Path(__file__), REPORT / "plan.json", REPORT / "construction.json", REPORT / "old_hard_c4/summary.csv",
            PREVIOUS / "plan.json", raw, ALLOCATION / "plan.json", FIRST / "plan.json", EXCHANGE / "plan.json",
            Path("src/drydistill/eval_score.py"), Path("scripts/score_qwen15b_multilingual_ffn.py"))
    official_data = read(FIRST / "plan.json")
    plan = {"candidate": candidate, "old_same_physical_cost": {"path": parent["source"], "files": parent["source_files"]},
            "strong": parent["strong_comparison"], "teacher": {"path": parent["teacher"], "files": parent["teacher_files"]},
            "new_c4": c4_details, "new_languages": languages_details,"known_cohorts": sorted(sensitivity),
            "known_hard_c4": old_check, "old_raw_cache": str(raw), "settings": SETTINGS,
            "original_quality_teacher_cache": official_data["comparison_cache"]["formal"],
            "gates": {"fresh_c4_and_all_fresh_languages_teacher_comparison_upper_percent": 2,
                      "each_historical_language_teacher_comparison_upper_percent": 2, "known_hard_c4_teacher_upper_percent": 2,
                      "scope": "No repair, refit or branch selection after any scoring"},
            "references": {str(f): sha256(f) for f in refs}}
    return plan, primary, sensitivity, official_data


def run(args):
    OUT.mkdir(exist_ok=True)
    plan, primary, sensitivity, old_formal = prepare()
    lock = OUT / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Independent confirmation changed since preregistration")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    roles = {TEACHER: plan["teacher"], OLD: plan["old_same_physical_cost"], STRONG: plan["strong"], ARM: plan["candidate"]}
    cache = {}
    scope = sha256(lock)
    for role, evidence in roles.items():
        path = Path(evidence["path"])
        check_files(path, evidence["files"])
        if role not in (ARM, TEACHER):
            install_link(WORK / role, path)
        receipt = WORK / f"strict_confirmation_{role}.json"
        if receipt.exists():
            value = read(receipt)
            if value["scope"] != scope:
                raise ValueError("Wrong score cache protocol")
            cache[role] = value["scores"]
            continue
        model = load_checkpoint(path, args.device) if role == TEACHER else model_for(args, role)
        cache[role] = {}
        for cohort, rows in ({**primary, **sensitivity} if role == ARM else primary).items():
            cache[role][cohort] = score_task(model, rows, SETTINGS["logits_chunk"], True)
            print("Native strict scoring", role, cohort, len(cache[role][cohort]), flush=True)
        save(receipt, {"scope": scope, "scores": cache[role]})
        del model
        gc.collect()
    historical = defaultdict(list)
    with Path(plan["old_raw_cache"]).open() as fp:
        for row in csv.DictReader(fp):
            cohort = row["cohort"]
            if cohort.startswith("fresh_") and cohort != "fresh_c4":
                cohort = cohort.replace("fresh_", "split_")
            historical[cohort].append(row)
    output, detail = [], []
    for cohort, current in cache[ARM].items():
        controls = ({r: cache[r][cohort] for r in roles if r != ARM} if cohort in primary else
                    {r: [{"id": q["id"], "tokens": int(q["tokens"]), "nll": float(q[f"{r}_nll"])}
                         for q in historical[cohort]] for r in (TEACHER, OLD, STRONG)})
        for role, values in controls.items():
            check_rows(current, values)
            _, mean, lo, hi = relative(current, values)
            output.append({"cohort": cohort, "reference": role, "documents": len(current),
                           "relative_ppl_pct": mean, "lower_pct": lo, "upper_pct": hi})
        detail.extend({"cohort": cohort, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                       **{f"{r}_nll": values[i]["nll"] for r, values in controls.items()}} for i, row in enumerate(current))
    csv_save(OUT / "summary.csv", output)
    csv_save(OUT / "per_document.csv", detail)
    failing = {r["cohort"]: r["upper_pct"] for r in output if r["reference"] == TEACHER and r["upper_pct"] > 2}
    decision = {"failures": failing, "formal_original_open": not failing, "summary_sha256": sha256(OUT / "summary.csv"),
                "protocol_sha256": scope}
    save(OUT / "decision.json", decision)
    print("Independent strict decisions", decision, flush=True)
    if not failing:
        formal(args, {**old_formal, "old_language": old_formal["original_rank512_raw_scores"]},
               {"files": {ARM: plan["candidate"]["files"]}}, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), report=REPORT, work=WORK, device="cuda:7"))
