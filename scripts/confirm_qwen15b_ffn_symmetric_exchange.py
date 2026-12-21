"""Freeze new natural texts and check the exact same-width FFN candidate."""

import argparse
import csv
import gc
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compression_nll import load_checkpoint
from eval_qwen15b_retied_tail_followup import ARM as TOKENIZER_ROLE, baseline_inputs
from eval_qwen15b_row_trust_role_attribution import inputs as historical_languages
import confirm_qwen15b_basis_anchored_context as inherited
import fetch_qwen15b_row_trust_opus as publication
from report_query_frontier import relative, save as csv_save
from score_qwen15b_ffn_symmetric_exchange import ARM, BASE, PRIOR, REPORT, WORK, model_for
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import read
from score_qwen15b_split_tail_directions import ALLOCATION, EXCHANGE, FIRST, PAIRS, REPORT as SPLIT, TEACHER, WINDOW
from score_qwen15b_split_tail_directions import archived_lines, known_lines, normalize, old_training, token_hash
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows


OUT = REPORT / "natural_confirmation"
SALT = "qwen15b-symmetric-ffn-exchange-blind-v1"
N_DOCS = 72


def acquire():
    out = WORK / "new_natural_opus_raw"
    out.mkdir(parents=True, exist_ok=True)
    ranges = [(pair, offset) for pair in sorted(set(PAIRS.values())) for offset in
              (tuple(532100 + 100 * i for i in range(8)) if pair == "en-hi" else tuple(748000 + 8192 * i for i in range(8)))]
    path = out / "manifest.json"
    if not path.exists():
        with patch.object(publication, "OUT", out), ThreadPoolExecutor(max_workers=12) as pool:
            files = list(pool.map(publication.fetch, ranges))
        save(path, {"repo": publication.REPO, "revision": publication.REVISION, "split": "train", "files": files})
    return path


def fresh_languages(tokenizer, plan):
    earlier_fit = read(PRIOR / "plan.json")
    earlier = read(PRIOR / "strict_confirmation/protocol.json")
    earlier_source = Path(earlier["new_languages"]["reference_source"]) if "reference_source" in earlier["new_languages"] else next(
        Path(x) for x in earlier["new_languages"]["supplemental_publication"] if x.endswith("manifest.json"))
    alternate = read(ALLOCATION / "plan.json")
    fitting_source = Path(alternate["fresh_language"]["official_manifest"])
    old = read(FIRST / "plan.json")
    earliest_source = Path(old["fresh_languages"]["manifest"])
    registered = acquire()
    latest = archived_lines(registered, "row_trust_fresh", True)
    denied, files = known_lines(old_training(read(EXCHANGE / "plan.json"), tokenizer), tokenizer)
    source_rows = {}
    for key, file, use, kind in (("oldest", earliest_source, "", False), ("older_eval", fitting_source, "independent_evaluation", True),
                                 ("older_train", fitting_source, "fit_only", True), ("previous_eval", earlier_source, "row_trust_fresh", True)):
        source_rows[key] = archived_lines(file, use, kind)
        files.append(file)
    for maps in source_rows.values():
        for pair, rows in maps.items():
            if set(rows) & set(latest[pair]):
                raise ValueError("Publication source indices intersect a prior data pool")
            denied.update(normalize(value) for translations in rows.values() for value in translations.values())
    for source in plan["references"].values():
        raw = Path(source["path"])
        if sha256(raw) != source["sha256"]:
            raise ValueError("Changed the current training-only published source")
        denied.update(normalize(value) for row in read(raw)["rows"] for value in row["row"]["translation"].values())
        files.append(raw)
    docs, notes, selected = {}, {}, set()
    for lang, pair in PAIRS.items():
        gathered, detail, group = [], [], []
        for index in sorted(latest[pair], key=lambda key: digest(f"{SALT}/{pair}/{key}".encode()).digest()):
            text = latest[pair][index][lang].strip()
            clean = normalize(text)
            if len(clean) < 8 or clean in denied or clean in selected:
                continue
            selected.add(clean)
            group.append((index, text, clean))
            if len(group) != 4:
                continue
            ids = tokenizer.encode("\n".join(row[1] for row in group), add_special_tokens=False).ids[:512]
            if len(ids) >= 32:
                name = f"symmetric-ffn-opus-{lang}-{len(gathered):03d}"
                gathered.append((name, ids))
                detail.append({"id": name, "source_rows": [r[0] for r in group], "targets": len(ids) - 1,
                               "token_sha256": token_hash(ids), "normalized_sha256": [digest(r[2].encode()).hexdigest() for r in group]})
            group = []
            if len(gathered) == N_DOCS:
                break
        if len(gathered) != N_DOCS:
            raise ValueError(f"Exhausted truly unseen independent {lang}: {len(gathered)} retained docs")
        docs[lang], notes[lang] = gathered, detail
    if selected & denied:
        raise ValueError("Novel same-width FFN evaluation overlaps previous sources")
    return docs, {"documents": notes, "excluded_normalized_texts": len(denied), "normalized_overlap": 0,
                  "old_source_row_overlap": 0, "same_repo_revision": publication.REVISION,
                  "manifest": str(registered), "file_hashes": {str(p): sha256(p) for p in (*files, registered)},
                  "explicit_probe_hashes": earlier_fit["source_references"]}


def prep():
    source = read(REPORT / "plan.json")
    anchor = source["anchor"]
    tokenizer = Tokenizer.from_file(str(Path(anchor["path"]) / "tokenizer.json"))
    split = read(SPLIT / "plan.json")
    previous = read(PRIOR / "strict_confirmation/protocol.json")
    old = read(SPLIT.parent / "qwen15b_basis_anchored_context/strict_confirmation/protocol.json")
    old_hosts = inherited.old_c4_hosts_and_texts
    def excluded_hosts():
        hosts, texts, refs = old_hosts()
        for stage in (old, previous):
            for rec in stage["new_c4"]["records"]:
                hosts.add(rec["host"])
                texts.add(rec["text_sha256"])
        return hosts, texts, refs
    with patch.multiple(inherited, SALT=SALT, REPORT=REPORT, old_c4_hosts_and_texts=excluded_hosts):
        c4, c4_notes = inherited.c4_data(tokenizer, split)
    lang, lang_notes = fresh_languages(tokenizer, source)
    exposed = historical_languages(tokenizer)
    settings = inherited.SETTINGS
    def prepare(group, cap):
        return list(batches([s for name, ids in group for s in wiki_windows(name, ids, cap)], settings["tokens_per_batch"]))
    fresh = {"fresh_c4": prepare(c4, WINDOW), **{f"fresh_{k}": prepare(v, 512) for k, v in lang.items()}}
    existing = {k: prepare(v, 512) for k, v in exposed.items()}
    existing["old_known_hard_c4"] = list(batches(list(baseline_inputs({"old_hard_C4": split["old_hard_C4"],
                    "checkpoints": {TOKENIZER_ROLE: {"path": anchor["path"]}}})), settings["tokens_per_batch"]))
    refs = [Path(__file__), REPORT / "plan.json", PRIOR / "construction.json", PRIOR / "strict_confirmation/protocol.json",
            PRIOR / "strict_confirmation/per_document.csv", PRIOR / "strict_confirmation/decision.json",
            SPLIT / "plan.json", Path("src/drydistill/eval_score.py")]
    natural = {"source_sha256": sha256(REPORT / "plan.json"), "anchor": anchor,
               "teacher": source["teacher"], "teacher_files": source["teacher_files"],
               "new_languages": lang_notes, "new_c4": c4_notes, "historical": sorted(existing),
               "hard_rule": "All 10 natural cohorts use full-teacher paired bootstrap 95% upper at most +2%; no further pruning selections",
               "references": {str(f): sha256(f) for f in refs}}
    return natural, fresh, existing


def run(args):
    OUT.mkdir(exist_ok=True)
    planned, fresh, existing = prep()
    lock = OUT / "protocol.json"
    if lock.exists() and read(lock) != planned:
        raise ValueError("Preregistered natural evaluation changed")
    if not lock.exists():
        save(lock, planned)
    if args.action == "freeze":
        return
    candidate = read(REPORT / "construction.json")
    probe = read(REPORT / "training_probe.json")
    if not probe["advance"] or candidate["plan_sha256"] != planned["source_sha256"]:
        raise ValueError("Same-width candidate without exact frozen proxy admission")
    if candidate["files"]["vocabulary.safetensors"] != planned["anchor"]["files"]["vocabulary.safetensors"]:
        raise ValueError("Frozen vocabulary changed across the FFN intervention")
    predictions = {}
    for role in (TEACHER, BASE, ARM):
        if role == TEACHER:
            path = Path(planned["teacher"])
            check_files(path, planned["teacher_files"])
            model = load_checkpoint(path, args.device)
        else:
            info = candidate if role == ARM else planned["anchor"]
            check_files(Path(info["path"]), info["files"])
            if role == BASE:
                install_link(WORK / role, Path(info["path"]))
            model = model_for(args, role)
        predictions[role] = {}
        for name, tokens in ({**fresh, **existing} if role == ARM else fresh).items():
            predictions[role][name] = score_task(model, tokens, inherited.SETTINGS["logits_chunk"], True)
            print("Symmetric FFN natural BF16", role, name, len(predictions[role][name]), flush=True)
        del model
        gc.collect()
    summary, raw = [], []
    with (PRIOR / "strict_confirmation/per_document.csv").open() as fp:
        archive = {(r["cohort"], r["id"]): r for r in csv.DictReader(fp) if r["cohort"] in existing}
    for name, values in predictions[ARM].items():
        current = sorted(values, key=lambda r: r["id"])
        controls = {}
        for role, nll_key in ((TEACHER, "teacher_nll"), (BASE, "candidate_nll")):
            rows = sorted(predictions[role][name], key=lambda r: r["id"]) if name in fresh else [
                {"id": r["id"], "tokens": int(archive[name, r["id"]]["tokens"]),
                 "nll": float(archive[name, r["id"]][nll_key])} for r in current]
            inherited.check_rows(current, rows)
            controls[role] = rows
            _, point, lo, hi = relative(current, rows)
            summary.append({"cohort": name, "reference": role, "documents": len(rows), "relative_ppl_pct": point,
                            "lower_pct": lo, "upper_pct": hi})
        raw.extend({"cohort": name, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                    **{f"{key}_nll": prev[i]["nll"] for key, prev in controls.items()}} for i, row in enumerate(current))
    csv_save(OUT / "summary.csv", summary)
    csv_save(OUT / "per_document.csv", raw)
    fails = {r["cohort"]: r["upper_pct"] for r in summary if r["reference"] == TEACHER and r["upper_pct"] > 2}
    save(OUT / "decision.json", {"failures": fails, "all_prespecified_pass": not fails, "summary_sha256": sha256(OUT / "summary.csv"),
                                 "protocol_sha256": sha256(lock), "construction_sha256": sha256(REPORT / "construction.json")})
    print("Symmetric FFN natural decisions", fails, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), report=REPORT, work=WORK, device="cuda:7"))
