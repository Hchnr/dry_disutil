"""Lock new natural texts and score one immutable posterior row-trust vocabulary."""

import argparse
import csv
import gc
import gzip
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compression_nll import load_checkpoint
from eval_qwen15b_retied_tail_followup import ARM as TOKENIZER_ROLE, baseline_inputs
from report_query_frontier import relative, save as csv_save
import confirm_qwen15b_basis_anchored_context as prior
import score_qwen15b_posterior_row_trust as candidate
from fetch_qwen15b_row_trust_opus import OUT as PUBLICATION, REVISION
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_split_tail_directions import WINDOW, archived_lines, normalize, token_hash
from tokenizers import Tokenizer

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows


REPORT, WORK, ARM = candidate.REPORT, candidate.WORK, candidate.ARM
OUT = REPORT / "strict_confirmation"
BASE, STRONG, TEACHER = candidate.base.ARM, prior.STRONG, prior.TEACHER
SALTED_SELECTION = "qwen128-posterior-row-trust-confirm-v1"
sha256, read, model_for = candidate.sha256, candidate.read, candidate.model_for


def previous_raw_languages(earlier, tokenizer):
    allocation = read(prior.ALLOCATION / "plan.json")
    manifest = Path(allocation["fresh_language"]["official_manifest"])
    raw = archived_lines(manifest, "independent_evaluation", True)
    windows, texts, rows = {}, set(), defaultdict(set)
    for lang, docs in earlier["new_languages"]["selected"].items():
        pair = prior.PAIRS[lang]
        group = []
        for note in docs:
            sentences = [raw[pair][i][lang].strip() for i in note["source_rows"]]
            ids = tokenizer.encode("\n".join(sentences), add_special_tokens=False).ids[:512]
            if token_hash(ids) != note["token_sha256"]:
                raise ValueError("The last frozen evaluation IDs changed")
            group.append((note["id"], ids))
            texts.update(normalize(t) for t in sentences)
            rows[pair].update(note["source_rows"])
        windows[lang] = group
    return windows, texts, rows


def fresh_inputs(freeze, earlier, tokenizer, previous):
    old_languages, excluded_text, used_rows = previous_raw_languages(earlier, tokenizer)
    known_hosts, known_lines, previous_eval = prior.old_c4_hosts_and_texts, prior.known_lines, prior.previous_eval
    source = PUBLICATION / "manifest.json"
    publication = read(source)
    if publication["revision"] != REVISION or publication["split"] != "train":
        raise ValueError("Invalid disjoint OPUS100 publication")
    supplement = archived_lines(source, "row_trust_fresh", True)

    def including_last_hosts():
        hosts, hashes, references = known_hosts()
        for row in earlier["new_c4"]["records"]:
            hosts.add(row["host"])
            hashes.add(row["text_sha256"])
        source = candidate.base.REPORT / "strict_confirmation/protocol.json"
        return hosts, hashes, {**references, str(source): sha256(source)}

    def including_probe_lines(train, tok):
        texts, references = known_lines(train, tok)
        return texts | excluded_text, [*references, candidate.base.REPORT / "strict_confirmation/protocol.json"]

    def including_last_rows(plan, tok, latest):
        data, texts, rows = previous_eval(plan, tok, latest)
        if latest:
            old_publication = archived_lines(Path(plan["official_manifest"]), "independent_evaluation", True)
            for pair in old_publication:
                if set(old_publication[pair]) & set(supplement[pair]):
                    raise ValueError("Old and fresh raw public row ranges overlap")
                rows[pair].update(old_publication[pair])
                rows[pair].update(used_rows[pair])
        return data, texts, rows

    def including_fresh_publication(path, kind, latest):
        records = archived_lines(path, kind, latest)
        if latest and kind == "independent_evaluation":
            for pair, values in supplement.items():
                records[pair].update(values)
        return records

    with patch.multiple(prior, old_c4_hosts_and_texts=including_last_hosts, known_lines=including_probe_lines,
                        previous_eval=including_last_rows, archived_lines=including_fresh_publication,
                        SALT=SALTED_SELECTION, REPORT=REPORT):
        c4, details_c4 = prior.c4_data(tokenizer, previous)
        languages, now, old, split, details_languages = prior.language_data(tokenizer, previous)
    details_languages["supplemental_publication"] = {str(source): sha256(source), **{
        entry["file"]: sha256(Path(entry["file"])) for entry in publication["files"]}}
    known = {f"old_{lang}": rows for lang, rows in prior.fixed_inputs(previous["factorial_inputs"]).items() if lang != "blind_c4"}
    for prefix, cohorts in (("now", now), ("new", old), ("split", split), ("anchored", old_languages)):
        known.update({f"{prefix}_{lang}": batch(group, 512) for lang, group in cohorts.items()})
    tokenizer_spec = {TOKENIZER_ROLE: {"path": freeze["source"]}}
    known["anchored_c4"] = list(batches(list(baseline_inputs({"old_hard_C4": earlier["new_c4"],
                                                            "checkpoints": tokenizer_spec})), prior.SETTINGS["tokens_per_batch"]))
    known["old_known_hard_c4"] = list(batches(list(baseline_inputs({"old_hard_C4": previous["old_hard_C4"],
                                                                  "checkpoints": tokenizer_spec})), prior.SETTINGS["tokens_per_batch"]))
    return {"fresh_c4": batch(c4, WINDOW), **{f"fresh_{lang}": batch(rows, 512) for lang, rows in languages.items()}}, known, details_c4, details_languages


def batch(rows, n):
    return list(batches([s for key, ids in rows for s in wiki_windows(key, ids, n)], prior.SETTINGS["tokens_per_batch"]))


def prepare():
    freeze = read(REPORT / "plan.json")
    earlier_path = candidate.base.REPORT / "strict_confirmation/protocol.json"
    earlier = read(earlier_path)
    previous = read(prior.PREVIOUS / "plan.json")
    tokenizer = Tokenizer.from_file(str(Path(freeze["source"]) / "tokenizer.json"))
    fresh, known, c4, languages = fresh_inputs(freeze, earlier, tokenizer, previous)
    prior_raw = earlier_path.with_name("per_document.csv")
    hard_raw = candidate.base.REPORT / "old_hard_c4/per_document.csv"
    refs = (Path(__file__), REPORT / "plan.json", earlier_path, prior_raw, hard_raw, Path(prior.__file__),
            prior.PREVIOUS / "plan.json", Path("src/drydistill/eval_score.py"))
    plan = {"recipe_sha256": sha256(REPORT / "plan.json"), "new_c4": c4, "new_languages": languages,
            "expected_known_cohorts": sorted(known), "teacher": earlier["teacher"], "strong": earlier["strong"],
            "anchored": {"path": freeze["source"], "files": freeze["anchor"]["files"]},
            "raw_historical": str(prior_raw), "raw_old_hard": str(hard_raw), "references": {str(f): sha256(f) for f in refs},
            "bounds": {"natural_full_teacher_upper_pct_each": 2, "formal_gate": "all natural cohorts and the probe prerequisite"},
            "settings": prior.SETTINGS}
    return plan, fresh, known


def pinned_rows(plan, tokenizer):
    for file, expected in plan["new_languages"]["supplemental_publication"].items():
        if sha256(file) != expected:
            raise ValueError(f"Changed independently frozen language publication {file}")
    raw = archived_lines(PUBLICATION / "manifest.json", "row_trust_fresh", True)
    earlier = read(candidate.base.REPORT / "strict_confirmation/protocol.json")
    previous = read(prior.PREVIOUS / "plan.json")
    freeze = read(REPORT / "plan.json")
    intervals = plan["new_languages"]["selected"]
    fresh = {}
    for lang, records in intervals.items():
        windows = []
        for r in records:
            text = "\n".join(raw[prior.PAIRS[lang]][i][lang].strip() for i in r["source_rows"])
            ids = tokenizer.encode(text, add_special_tokens=False).ids[:512]
            if token_hash(ids) != r["token_sha256"]:
                raise ValueError("New OPUS replay differs")
            windows.append((r["id"], ids))
        fresh[f"fresh_{lang}"] = batch(windows, 512)
    primary = plan["new_c4"]
    spec = {TOKENIZER_ROLE: {"path": freeze["source"]}}
    fresh["fresh_c4"] = list(batches(list(baseline_inputs({"old_hard_C4": primary, "checkpoints": spec})),
                                    prior.SETTINGS["tokens_per_batch"]))
    _, history, _, _ = fresh_inputs(freeze, earlier, tokenizer, previous)
    return fresh, history


def sorted_cache(plan):
    cohorts = defaultdict(dict)
    for key in ("raw_historical", "raw_old_hard"):
        with Path(plan[key]).open() as fp:
            for row in csv.DictReader(fp):
                name = row.get("cohort", "old_known_hard_c4")
                if name.startswith("fresh_"):
                    name = name.replace("fresh_", "anchored_")
                cohorts[name][row["id"]] = row
    return cohorts


def run(args):
    OUT.mkdir(exist_ok=True)
    lock = OUT / "protocol.json"
    if args.action == "freeze":
        records, _, _ = prepare()
        if lock.exists() and read(lock) != records:
            raise ValueError("Changed supplemental natural data preregistration")
        if not lock.exists():
            save(lock, records)
        return
    plan = read(lock)
    for file, expected in plan["references"].items():
        if sha256(file) != expected:
            raise ValueError(f"Changed confirmation input {file}")
    gate = read(REPORT / "conditional_gate.json")
    if not gate["advance"]:
        print("Pre-registered conditional gate did not advance", gate, flush=True)
        return
    record = read(REPORT / "construction.json")
    if record["plan_sha256"] != plan["recipe_sha256"]:
        raise ValueError("Different candidate model at strict scoring")
    check_files(Path(record["path"]), record["files"])
    tokenizer = Tokenizer.from_file(str(Path(record["path"]) / "tokenizer.json"))
    fresh, history = pinned_rows(plan, tokenizer)
    if sorted(history) != plan["expected_known_cohorts"]:
        raise ValueError("Missing prior natural exposure suite")
    measured = {}
    for role, evidence in ((TEACHER, plan["teacher"]), (STRONG, plan["strong"]), (BASE, plan["anchored"]), (ARM, record)):
        path = Path(evidence["path"])
        check_files(path, evidence["files"])
        if role not in (TEACHER, ARM):
            install_link(WORK / role, path)
        model = load_checkpoint(path, args.device) if role == TEACHER else model_for(args, role)
        cohorts = {**fresh, **history} if role == ARM else fresh
        measured[role] = {}
        for name, rows in cohorts.items():
            measured[role][name] = score_task(model, rows, prior.SETTINGS["logits_chunk"], True)
            print("Posterior row native confirmation", role, name, len(measured[role][name]), flush=True)
        del model
        gc.collect()
    cache = sorted_cache(plan)
    summary, details = [], []
    for cohort, current in measured[ARM].items():
        indexed = sorted(current, key=lambda r: r["id"])
        references = {}
        for role in (TEACHER, STRONG, BASE):
            if cohort in fresh:
                values = sorted(measured[role][cohort], key=lambda r: r["id"])
            else:
                key = "candidate_nll" if role == BASE else f"{role}_nll"
                values = [{"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row[key])}
                          for _, row in sorted(cache[cohort].items())]
            prior.check_rows(indexed, values)
            references[role] = values
            _, mean, lo, hi = relative(indexed, values)
            summary.append({"cohort": cohort, "reference": role, "documents": len(values), "relative_ppl_pct": mean,
                            "lower_pct": lo, "upper_pct": hi})
        details.extend({"cohort": cohort, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                        **{f"{key}_nll": values[i]["nll"] for key, values in references.items()}}
                       for i, row in enumerate(indexed))
    csv_save(OUT / "summary.csv", summary)
    csv_save(OUT / "per_document.csv", details)
    fails = {r["cohort"]: r["upper_pct"] for r in summary if r["reference"] == TEACHER and r["upper_pct"] > 2}
    save(OUT / "decision.json", {"failures": fails, "formal_original_open": not fails, "summary_sha256": sha256(OUT / "summary.csv"),
                                 "preregistration_sha256": sha256(lock), "construction_sha256": sha256(REPORT / "construction.json")})
    print("Posterior row strict decision", fails, flush=True)
    if not fails:
        old = read(prior.FIRST / "plan.json")
        prior.formal(args, {**old, "old_language": old["original_rank512_raw_scores"]}, {"files": {ARM: record["files"]}}, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), report=REPORT, work=WORK, device="cuda:7"))
