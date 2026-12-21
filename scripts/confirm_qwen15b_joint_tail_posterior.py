"""Independent natural checks of the one joint-posterior vocabulary checkpoint."""

import argparse
import csv
import gc
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from unittest.mock import patch

import torch
from compression_nll import load_checkpoint
import confirm_qwen15b_basis_anchored_context as utility
from eval_qwen15b_retied_tail_followup import ARM as TOKENIZER_ROLE, baseline_inputs
from eval_qwen15b_row_trust_role_attribution import inputs as historical_languages
from fetch_qwen15b_row_trust_opus import HEADERS, REPO, REVISION
from report_query_frontier import relative, save as csv_save
from score_qwen15b_joint_tail_posterior import ARM, BASE, REPORT, WORK, ffn, model_for
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_split_tail_directions import ALLOCATION, EXCHANGE, FIRST, PAIRS, REPORT as SPLIT, TEACHER, WINDOW
from score_qwen15b_split_tail_directions import archived_lines, known_lines, normalize, old_training, token_hash
from score_qwen15b_vocab_subspace import read
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows


OUT = REPORT / "natural_confirmation"
SALT = "qwen15b-joint-tail-posterior-natural-v1"


def official_test(split):
    cache = WORK / f"official_opus_{split}"
    cache.mkdir(exist_ok=True)
    lock = cache / f"official_{split}_manifest.json"
    if lock.exists():
        return lock
    def fetch(job):
        pair, offset = job
        url = "https://datasets-server.huggingface.co/rows?" + urlencode(
            {"dataset": REPO, "config": pair, "split": split, "offset": offset, "length": 100})
        file = cache / f"{split}-{pair}-{offset}.json"
        if not file.exists():
            for attempt in range(3):
                try:
                    file.write_bytes(urlopen(Request(url, headers=HEADERS), timeout=15).read())
                    break
                except OSError:
                    if attempt == 2:
                        raise
        if [r["row_idx"] for r in read(file)["rows"]] != list(range(offset, offset + 100)):
            raise ValueError(f"Wrong official {split} ranges for {pair} at {offset}")
        return {"use": "fresh_official", "file": str(file), "sha256": sha256(file), "pair": pair,
                "offset": offset, "url": url, "split": split}
    tasks = [(pair, i) for pair in sorted(set(PAIRS.values())) for i in (range(1050, 1850, 100) if split == "test" else
              range(533200, 534000, 100) if pair == "en-hi" else range(815000, 815000 + 8192 * 8, 8192))]
    with ThreadPoolExecutor(max_workers=12) as pool:
        save(lock, {"repo": REPO, "revision": REVISION, "split": split, "files": list(pool.map(fetch, tasks))})
    return lock


def language_data(tokenizer, plan, split="test", exhausted=None):
    anchor_plan = read(ffn.REPORT / "plan.json")
    known, paths = known_lines(old_training(read(EXCHANGE / "plan.json"), tokenizer), tokenizer)
    ranges = [*plan["source_rows"].values(), *anchor_plan["references"].values()]
    oldest = Path(read(FIRST / "plan.json")["fresh_languages"]["manifest"])
    earlier = Path(read(ALLOCATION / "plan.json")["fresh_language"]["official_manifest"])
    posterior = read(ffn.PRIOR / "strict_confirmation/protocol.json")["new_languages"]["supplemental_publication"]
    ffn_natural = read(ffn.REPORT / "natural_confirmation/protocol.json")["new_languages"]["manifest"]
    paths.extend((oldest, earlier, Path(ffn_natural)))
    ranges.extend(read(earlier)["files"])
    ranges.extend({"path": spec["path"], "sha256": spec["sha256"]} for spec in read(oldest)["raw_future_evaluation_only"])
    ranges.extend({"path": f, "sha256": h} for f, h in posterior.items() if not f.endswith("manifest.json"))
    ranges.extend(read(Path(ffn_natural))["files"])
    for entry in ranges:
        file = Path(entry.get("path", entry.get("file")))
        if sha256(file) != entry["sha256"]:
            raise ValueError(f"A registered training or former held-out file changed: {file}")
        known.update(normalize(text) for row in read(file)["rows"] for text in row["row"]["translation"].values())
        paths.append(file)
    archive = official_test(split)
    kind = "fresh_official_test" if split == "test" else "fresh_official"
    source = archived_lines(archive, kind, True)
    docs, records, used = {}, {}, set()
    for lang, pair in PAIRS.items():
        grouped, cases, notes = [], [], []
        for i in sorted(source[pair], key=lambda j: digest(f"{SALT}/opus/{pair}/{j}".encode()).digest()):
            text = source[pair][i][lang].strip()
            key = normalize(text)
            if len(key) < 8 or key in known or key in used:
                continue
            used.add(key)
            grouped.append((i, text, key))
            if len(grouped) != 4:
                continue
            seq = tokenizer.encode("\n".join(x[1] for x in grouped), add_special_tokens=False).ids[:512]
            if len(seq) >= 32:
                id_ = f"joint-tail-official-{split}-{lang}-{len(cases):03d}"
                notes.append({"id": id_, "token_sha256": token_hash(seq), "targets": len(seq) - 1,
                              "row_ids": [r[0] for r in grouped], "normalized_sha256": [digest(r[2].encode()).hexdigest() for r in grouped]})
                cases.append((id_, seq))
            grouped = []
            if len(cases) == 72:
                break
        if len(cases) != 72:
            if split == "test":
                return language_data(tokenizer, plan, "train", {"language": lang, "available_documents": len(cases),
                                     "prior_official_test_manifest_sha256": sha256(archive)})
            raise ValueError(f"Untouched official {split} source exhaustion for {lang}: {len(cases)}")
        docs[lang], records[lang] = cases, notes
    if used & known:
        raise ValueError("Reference-training normalized text overlap")
    refs = [archive, *paths, *[Path(entry["file"]) for entry in read(archive)["files"]]]
    return docs, {"official_split": split, "official_manifest": str(archive), "known_texts_excluded": len(known),
                  "normalized_overlap": 0, "earlier_official_test_source_exhaustion": exhausted,
                  "documents": records, "reference_sha256": {str(p): sha256(p) for p in refs}}


def prepare():
    plan = read(REPORT / "plan.json")
    anchor = plan["anchor"]
    old = read(SPLIT / "plan.json")
    tokenizer = Tokenizer.from_file(str(Path(anchor["path"]) / "tokenizer.json"))
    old_hosts = utility.old_c4_hosts_and_texts
    all_prior = [*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                 *SPLIT.parent.glob("qwen15b_*/strict_confirmation/protocol.json")]
    all_prior = [p for p in all_prior if OUT not in p.parents]
    def historical_hosts():
        hosts, texts, refs = old_hosts()
        for p in all_prior:
            for row in read(p).get("new_c4", {}).get("records", []):
                hosts.add(row["host"])
                texts.add(row["text_sha256"])
            refs[str(p)] = sha256(p)
        return hosts, texts, refs
    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, old_c4_hosts_and_texts=historical_hosts):
        new_c4, c4_notes = utility.c4_data(tokenizer, old)
    new_languages, notes = language_data(tokenizer, plan)
    def make(docs, cap):
        return list(batches([s for name, ids in docs for s in wiki_windows(name, ids, cap)], utility.SETTINGS["tokens_per_batch"]))
    new = {"fresh_c4": make(new_c4, WINDOW), **{f"fresh_{k}": make(v, 512) for k, v in new_languages.items()}}
    historical = {k: make(v, 512) for k, v in historical_languages(tokenizer).items()}
    historical["old_known_hard_c4"] = list(batches(list(baseline_inputs({"old_hard_C4": old["old_hard_C4"],
                    "checkpoints": {TOKENIZER_ROLE: {"path": anchor["path"]}}})), utility.SETTINGS["tokens_per_batch"]))
    previous = ffn.REPORT / "natural_confirmation/per_document.csv"
    refs = (Path(__file__), REPORT / "plan.json", ffn.REPORT / "construction.json", previous,
            SPLIT / "plan.json", Path("src/drydistill/eval_score.py"))
    return {"anchor": anchor, "recipe_sha256": sha256(REPORT / "plan.json"), "teacher": plan["teacher"],
            "teacher_files": plan["teacher_files"], "new_c4": c4_notes, "new_languages": notes,
            "historical_cohorts": sorted(historical), "previous_native": str(previous), "scope": "same candidate, natural +2% all ten",
            "references": {str(p): sha256(p) for p in refs}}, new, historical


def run(args):
    OUT.mkdir(exist_ok=True)
    plan, new, old = prepare()
    lock = OUT / "protocol.json"
    if lock.exists() and plan != read(lock):
        raise ValueError("Changed prelocked natural language confirmation")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    candidate = read(REPORT / "construction.json")
    if not read(REPORT / "decision.json")["advance"] or candidate["plan_sha256"] != plan["recipe_sha256"]:
        raise ValueError("Probe prerequisites or physical fourth model identity not met")
    if candidate["files"]["model.safetensors"] != plan["anchor"]["files"]["model.safetensors"]:
        raise ValueError("Arabic-performing FFN weights differ")
    scores = {}
    for role in (TEACHER, BASE, ARM):
        if role == TEACHER:
            source = Path(plan["teacher"])
            check_files(source, plan["teacher_files"])
            model = load_checkpoint(source, args.device)
        else:
            entity = candidate if role == ARM else plan["anchor"]
            source = Path(entity["path"])
            check_files(source, entity["files"])
            if role == BASE:
                install_link(WORK / BASE, source)
            model = model_for(args, role)
        scores[role] = {}
        for name, entries in ({**new, **old} if role == ARM else new).items():
            scores[role][name] = score_task(model, entries, utility.SETTINGS["logits_chunk"], True)
            print("Joint posterior natural BF16", role, name, len(scores[role][name]), flush=True)
        del model
        gc.collect()
    with Path(plan["previous_native"]).open() as fp:
        archived = {(r["cohort"], r["id"]): r for r in csv.DictReader(fp) if r["cohort"] in old}
    report, raw = [], []
    for name, rows in scores[ARM].items():
        current = sorted(rows, key=lambda r: r["id"])
        controls = {}
        for role, key in ((TEACHER, "teacher_nll"), (BASE, "candidate_nll")):
            control = (sorted(scores[role][name], key=lambda r: r["id"]) if name in new else
                       [{"id": r["id"], "tokens": int(archived[name, r["id"]]["tokens"]),
                         "nll": float(archived[name, r["id"]][key])} for r in current])
            utility.check_rows(current, control)
            controls[role] = control
            _, change, low, high = relative(current, control)
            report.append({"cohort": name, "reference": role, "documents": len(current), "relative_pct": change,
                           "lower_pct": low, "upper_pct": high})
        raw.extend({"cohort": name, "id": r["id"], "tokens": r["tokens"], "candidate_nll": r["nll"],
                    **{f"{role}_nll": prev[i]["nll"] for role, prev in controls.items()}} for i, r in enumerate(current))
    csv_save(OUT / "summary.csv", report)
    csv_save(OUT / "per_document.csv", raw)
    misses = {r["cohort"]: r["upper_pct"] for r in report if r["reference"] == TEACHER and r["upper_pct"] > 2}
    save(OUT / "decision.json", {"misses": misses, "all_predeclared_pass": not misses, "protocol_sha256": sha256(lock),
                                 "summary_sha256": sha256(OUT / "summary.csv")})
    print("Joint posterior natural decisions", misses, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), report=REPORT, work=WORK, device="cuda:7"))
