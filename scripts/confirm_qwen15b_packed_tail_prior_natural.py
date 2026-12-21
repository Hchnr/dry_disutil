"""Replay the stronger original Qwen natural-quality gates on the one packed checkpoint."""

import argparse
import csv
import gc
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from eval_qwen15b_retied_tail_followup import ARM as TOKENIZER_ROLE, baseline_inputs
from eval_qwen15b_row_trust_role_attribution import inputs as historical_languages
from export_qwen15b_packed_tail_residual import ARM, BASE, PREVIOUS, REPORT, WORK
from report_query_frontier import relative, save as csv_save
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_split_tail_directions import FIRST, PAIRS, REPORT as SPLIT, TEACHER, WINDOW, archived_lines
from score_qwen15b_vocab_subspace import model_for, read, token_hash
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.qwen_packed_tail_residual import restore_packed_tail


OUT = REPORT / "strict_prior_natural"
AR_RU_ARCHIVE = SPLIT.parent / "qwen15b_joint_tail_posterior/natural_confirmation"


def static_c4(spec, tokenizer):
    file = Path(spec["path"])
    if sha256(file) != spec["sha256"]:
        raise ValueError("Frozen C4 publication changed")
    lookup = {int(r["id"].rsplit("-", 1)[1]): r for r in spec["records"]}
    recovered = {}
    with gzip.open(file, "rt", encoding="utf8") as raw:
        for i, line in enumerate(raw):
            if i not in lookup:
                continue
            sample = lookup[i]
            seq = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False).ids[:WINDOW]
            if token_hash(seq) != sample["token_sha256"]:
                raise ValueError("Earlier C4 token digest changed")
            recovered[sample["id"]] = seq
    return [(r["id"], recovered[r["id"]]) for r in spec["records"]]


def freeze():
    evidence = read(REPORT / "fresh_natural_tail/decision.json")
    if not evidence["admitted_for_follow_up"] or evidence["summary_sha256"] != sha256(REPORT / "fresh_natural_tail/summary.csv"):
        raise ValueError("The exact new exposed cohort did not admit the subsequent natural confirmation")
    original = read(REPORT / "plan.json")
    candidate = read(REPORT / "construction.json")
    practical = read(REPORT / "runtime_storage_audit.json")
    if (candidate["plan_sha256"] != sha256(REPORT / "plan.json") or
            practical["construction_sha256"] != sha256(REPORT / "construction.json")):
        raise ValueError("Packed artifact or runtime storage receipt changed")
    previous = PREVIOUS / "natural_confirmation"
    prior = read(previous / "protocol.json")
    prior_decision = read(previous / "decision.json")
    if prior_decision["protocol_sha256"] != sha256(previous / "protocol.json"):
        raise ValueError("Earlier 528-document confirmation source changed")
    second = read(AR_RU_ARCHIVE / "protocol.json")
    older = read(SPLIT / "plan.json")
    tokenizer = Tokenizer.from_file(str(Path(original["base"]["path"]) / "tokenizer.json"))
    raw = archived_lines(Path(prior["new_languages"]["official_manifest"]), "fresh_official", True)
    fresh = {"fresh_c4": static_c4(prior["new_c4"], tokenizer)}
    for lang, rows in prior["new_languages"]["documents"].items():
        cases = []
        for row in rows:
            sentence = "\n".join(raw[PAIRS[lang]][i][lang].strip() for i in row["row_ids"])
            ids = tokenizer.encode(sentence, add_special_tokens=False).ids[:512]
            if token_hash(ids) != row["token_sha256"]:
                raise ValueError("Earlier 528-document OPUS source tokens changed")
            cases.append((row["id"], ids))
        fresh[f"fresh_{lang}"] = cases
    history = historical_languages(tokenizer)
    old_hard = older["old_hard_C4"]
    history["old_known_hard_c4"] = static_c4(old_hard, tokenizer)
    # Preserve the input order that the original baseline_inputs iterator gave score_task.
    history["old_known_hard_c4"].sort(key=lambda r: int(r[0].rsplit("-", 1)[1]))
    baseline_batches = list(baseline_inputs({"old_hard_C4": old_hard,
                                          "checkpoints": {TOKENIZER_ROLE: {"path": original["base"]["path"]}}}))
    historical_runner = Path("scripts/confirm_qwen15b_joint_tail_posterior.py").resolve()
    if (len(baseline_batches) != len(history["old_known_hard_c4"]) or prior["native_BF16_settings"] != SETTINGS
            or second["references"][str(historical_runner)] != sha256(historical_runner)):
        raise ValueError("Original harder C4 sampling/scoring settings differ")
    n_fresh = sum(map(len, fresh.values()))
    if n_fresh != 528 or {k:len(v) for k,v in history.items()} != {"new_ru": 72,"split_ar": 72,"old_known_hard_c4": 128}:
        raise ValueError("A previously locked natural panel is missing")
    records = {key: [{"id": i, "token_sha256": token_hash(x), "targets": len(x) - 1} for i,x in rows]
               for key,rows in {**fresh, **history}.items()}
    refs = (Path(__file__), REPORT / "plan.json", REPORT / "construction.json", REPORT / "runtime_storage_audit.json",
            REPORT / "fresh_natural_tail/decision.json", REPORT / "fresh_natural_tail/summary.csv",
            previous / "protocol.json", previous / "per_document.csv", previous / "decision.json", previous / "fresh_exposure.json",
            AR_RU_ARCHIVE / "protocol.json", AR_RU_ARCHIVE / "per_document.csv", AR_RU_ARCHIVE / "decision.json",
            SPLIT / "plan.json", Path("src/drydistill/qwen_packed_tail_residual.py"), Path("src/drydistill/eval_score.py"))
    plan = {"candidate": candidate, "same_width_prior_anchor": original["base"], "complete_teacher": original["teacher"],
            "additional_runtime_storage_bytes": practical["added_native_buffers_bytes"],
            "frozen_reference_sha256": {str(path): sha256(path) for path in refs}, "documents": records,
            "routine": SETTINGS, "source_scope": "Exactly earlier 528 normal natural texts plus 272 known harder historical RU/AR/C4 documents. "
               "No training, text reselection, new factor choice, or scoring-protocol change. Earlier teacher is archive reused after pinning digests. "
               "Earlier exact same-width RMS rows are reused for the 528 and recomputed on the three older challenge panels.",
            "admission": {"every_one_of_ten_full_teacher_ppl_95pct_upper_le_plus_pct": 2,
                          "matched_exposure": "Descriptive same-doc partition by unchanged approximate input/target membership; no control selection."}}
    return plan, fresh, history


def frozen_runtime(args, role):
    model = model_for(args, role)
    return restore_packed_tail(model) if role == ARM else model


def inputs(groups):
    return {k: list(batches([window for name, ids in rows for window in wiki_windows(name, ids, WINDOWS(k))],
                             SETTINGS["tokens_per_batch"])) for k, rows in groups.items()}


def WINDOWS(name):
    return WINDOW if name.endswith("c4") or name == "old_known_hard_c4" else 512


def archive(path, source_col, target_names):
    bag = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["cohort"] in target_names:
                bag[row["cohort"], row["id"]] = {"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row[source_col])}
    return bag


def projected_leaves(plan):
    records = read(FIRST / "plan.json")
    return {**records, "old_language": records["original_rank512_raw_scores"],
            "parameters": {ARM: plan["candidate"]["parameters"]}}


@torch.inference_mode()
def run(args):
    OUT.mkdir(exist_ok=True)
    plan, fresh, history = freeze()
    lock = OUT / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Historical replay protocol changed")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    check_files(Path(plan["candidate"]["path"]), plan["candidate"]["files"])
    check_files(Path(plan["same_width_prior_anchor"]["path"]), plan["same_width_prior_anchor"]["files"])
    check_files(Path(plan["complete_teacher"]["path"]), plan["complete_teacher"]["files"])
    if args.action == "utility":
        verified = read(OUT / "decision.json")
        if not verified["strict_teacher_all_ten_pass"] or verified["protocol_sha256"] != sha256(lock):
            raise ValueError("The stronger historical protocol has not qualified for the original utility tests")
        import score_qwen15b_vocab_subspace as scoring
        with patch.object(scoring, "model_for", frozen_runtime):
            formal(args, projected_leaves(plan), {"files": {ARM: plan["candidate"]["files"]}}, [ARM])
        return
    install_link(WORK / BASE, Path(plan["same_width_prior_anchor"]["path"]))
    old_body = frozen_runtime(args, BASE)
    old = {}
    for name, cases in inputs(history).items():
        old[name] = score_task(old_body, cases, SETTINGS["logits_chunk"], True)
        print("Recomputed RMS anchor, harder history", name, len(old[name]), flush=True)
    del old_body
    gc.collect()
    model = frozen_runtime(args, ARM)
    if model.dtype != torch.bfloat16 or sum(w.numel() for w in model.parameters()) != plan["candidate"]["parameters"]:
        raise ValueError("Packed model left the original physical BF16 runtime")
    current = {}
    for name, cases in inputs({**fresh, **history}).items():
        current[name] = score_task(model, cases, SETTINGS["logits_chunk"], True)
        print("Packed artifact strict replay", name, len(current[name]), flush=True)
    prior = PREVIOUS / "natural_confirmation/per_document.csv"
    historic = AR_RU_ARCHIVE / "per_document.csv"
    teacher = archive(prior, "teacher_nll", fresh) | archive(historic, "teacher_nll", history)
    control = archive(prior, "candidate_nll", fresh)
    control.update({(cohort, r["id"]): r for cohort, values in old.items() for r in values})
    all_inputs = {k: dict(v) for k,v in {**fresh, **history}.items()}
    mapping = read(Path(plan["same_width_prior_anchor"]["path"]) / "mapping.json")
    is_low = [i >= mapping["physical_size"] for i in mapping["tail_to_prototype"]]
    summary, details = [], []
    for name, rows in current.items():
        peers = {TEACHER: [teacher[name, r["id"]] for r in rows], BASE: [control[name, r["id"]] for r in rows]}
        for peer, values in peers.items():
            check_rows(rows, values)
            _, delta, low, high = relative(rows, values)
            summary.append({"cohort": name, "reference": peer, "documents": len(rows), "relative_pct": delta,
                            "lower_pct": low, "upper_pct": high})
        for i, row in enumerate(rows):
            ids = all_inputs[name][row["id"]]
            details.append({"cohort": name, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                            "approximate_input_hits": sum(is_low[z] for z in ids[:-1]),
                            "approximate_target_hits": sum(is_low[z] for z in ids[1:]),
                            **{f"{peer}_nll": values[i]["nll"] for peer, values in peers.items()}})
    csv_save(OUT / "summary.csv", summary)
    csv_save(OUT / "per_document.csv", details)
    exposure = []
    for cohort in current:
        rows = [r for r in details if r["cohort"] == cohort]
        for label, group in (("tail_seen", [r for r in rows if r["approximate_input_hits"] or r["approximate_target_hits"]]),
                             ("no_tail", [r for r in rows if not (r["approximate_input_hits"] or r["approximate_target_hits"])])):
            if not group:
                continue
            def prepared(name):
                return [{"id": r["id"], "tokens": r["tokens"], "nll": r[f"{name}_nll"]} for r in group]
            for reference in (TEACHER, BASE):
                _, delta, lo, hi = relative(prepared("candidate"), prepared(reference))
                exposure.append({"cohort": cohort, "partition": label, "reference": reference, "documents": len(group),
                                 "true_approximate_targets": sum(r["approximate_target_hits"] for r in group),
                                 "relative_pct": delta, "lower_pct": lo, "upper_pct": hi})
    csv_save(OUT / "matched_exposure_summary.csv", exposure)
    fails = {row["cohort"]: row["upper_pct"] for row in summary if row["reference"] == TEACHER and row["upper_pct"] > 2}
    decision = {"strict_teacher_all_ten_pass": not fails, "failed_upper_pct": fails, "protocol_sha256": sha256(lock),
                "summary_sha256": sha256(OUT / "summary.csv"), "exposure_sha256": sha256(OUT / "matched_exposure_summary.csv")}
    save(OUT / "decision.json", decision)
    print("Packed artifact stronger natural admission", decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), work=WORK, report=REPORT, device="cuda:7"))
