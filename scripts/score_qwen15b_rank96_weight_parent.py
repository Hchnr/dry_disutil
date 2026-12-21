"""Screen a single zero-new-data rank-96 physical Qwen on independent exposed natural text."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from compression_nll import load_checkpoint
import confirm_qwen15b_basis_anchored_context as utility
from export_qwen15b_rank96_weight_parent import ANCHOR, ARM, REPORT, load_native
from prepare_qwen15b_weight_parent_runtime import prepared_student
import replay_qwen15b_packed_tail_natural as replay
from report_query_frontier import relative, save as csv_save
import score_qwen15b_eight_term_tail_natural as earlier
import score_qwen15b_packed_tail_natural as scorer
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_split_tail_directions import REPORT as SPLIT
from score_qwen15b_vocab_subspace import read
from score_qwen15b_weight_parent_tail_natural import PREVIOUS as UPSTREAM, byte_scout_rows

from drydistill.eval_data import sha256
from drydistill.eval_run import save


OUT = REPORT / "fresh_capacity_screen"
BASE = "rank128_weight_parent_tail_residual"
TEACHER = "teacher"
SALT = "qwen15b-rank96-physical-screening-v1"
HISTORY = [*UPSTREAM, ANCHOR / "fresh_natural_tail/protocol.json"]
DEVICE = "cuda:7"
EXPOSED = 48
MAX_GROUPS = 384
FIELDS = {"ru_exposed": .5, "zh_exposed": .5, "ar_ordinary": .25, "c4_ordinary": .25}


def prepare():
    new, old = read(REPORT / "construction.json"), read(ANCHOR / "construction.json")
    teacher = read(REPORT / "plan.json")["teacher"]
    folder = Path(new["path"])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    mapping = read(folder / "mapping.json")
    source = (Path(__file__), Path(earlier.__file__), Path(scorer.__file__), Path(replay.__file__), REPORT / "plan.json",
              REPORT / "construction.json", REPORT / "static_rank_transfer.json", ANCHOR / "construction.json", *HISTORY)
    rule = {"source_sha256": {str(p): sha256(p) for p in source}, "candidate": new, "anchor": old, "teacher": teacher,
            "primary_gate": {"teacher_note": "Exposure-enriched full texts are compared with qualified physical rank128. The original ten "
                                             "teacher-relative +2% gates only run after all fresh candidate noninferiority gates pass.",
                             "max_paired_relative_ppl_upper_pct_against_qualified_rank128": FIELDS},
            "selection": "Fixed source order with exact text/row deduplication. Original tokenizer and unchanged logical tail membership; "
                         "48 new real tail-hit RU and 48 ZH, 24 no-hit controls each, 48 ordinary AR and 64 ordinary C4. Minimum 96 true tail "
                         "targets. Score all positions under the original full softmax. No older holdout score informs physical choices."}
    gate_lock = OUT / "preregistered_screen.json"
    OUT.mkdir(exist_ok=True)
    if gate_lock.exists() and read(gate_lock) != rule:
        raise ValueError("Capacity screen construction or advancement conditions changed")
    if not gate_lock.exists():
        save(gate_lock, rule)
    with patch.multiple(earlier, PREVIOUS=HISTORY, SIX=ANCHOR):
        past_words, past_rows, checks = earlier.old_publication_rows(tok)
    old = scorer.historical_opus
    byte_ranges = byte_scout_rows()

    def excluded(tokenizer):
        text, idx, refs = old(tokenizer)
        for pair, bank in past_rows.items():
            idx[pair].update(bank)
        for lo, hi in byte_ranges:
            idx["en-ru"].update(range(lo, hi))
        return text | past_words, idx, {**refs, **checks}

    with patch.multiple(scorer, WORK=earlier.RAW_POOL, SALT=SALT, EXPOSED=EXPOSED, MAX_GROUPS=MAX_GROUPS, historical_opus=excluded):
        cases, opus = scorer.choose_opus(tok, mapping)
    hits = sum(x["approximate_target_hits"] for k, v in opus["cohorts"].items() if k.endswith("_exposed") for x in v["documents"])
    if hits < 96:
        raise ValueError("The new physically unchanged tail set has insufficient independent exposure")
    past_c4 = utility.old_c4_hosts_and_texts
    catalogs = sorted({*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                       *SPLIT.parent.glob("qwen15b_*/strict_prior_natural/protocol.json"), *HISTORY})

    def skip_c4():
        hosts, texts, refs = past_c4()
        for p in catalogs:
            for row in read(p).get("new_c4", {}).get("records", []):
                hosts.add(row["host"])
                texts.add(row["text_sha256"])
            refs[str(p)] = sha256(p)
        return hosts, texts, refs

    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=64, old_c4_hosts_and_texts=skip_c4):
        cases["c4_ordinary"], c4 = utility.c4_data(tok, read(SPLIT / "plan.json"))
    lock = OUT / "protocol.json"
    record = {**rule, "screen_lock_sha256": sha256(gate_lock), "new_opus": opus, "new_c4": c4,
              "true_tail_targets_in_new_exposed_sets": hits, "excluded_byte_audit_russian_rows": sum(hi - lo for lo, hi in byte_ranges)}
    if lock.exists() and read(lock) != record:
        raise ValueError("The exact frozen rank96 independent screening documents changed")
    if not lock.exists():
        save(lock, record)
    print("Frozen screening real target hits", hits, {k: len(x) for k, x in cases.items()}, flush=True)


@torch.inference_mode()
def run():
    lock = OUT / "protocol.json"
    for p, digest in read(lock)["source_sha256"].items():
        if sha256(p) != digest:
            raise ValueError(f"The sealed independent source changed: {p}")
    with patch.object(scorer, "OUT", OUT):
        record, cases, mapping = replay.prepare_replay()
    modes = ((TEACHER, "teacher"), (BASE, "anchor"), (ARM, "candidate"))
    results = {}
    for role, key in modes:
        path = Path(record[key]["path"])
        check_files(path, record[key]["files"])
        if role == TEACHER:
            model = load_checkpoint(path, DEVICE)
        elif role == BASE:
            model = prepared_student(record[key], DEVICE)
        else:
            model = load_native(DEVICE)
        results[role] = {group: scorer.score(model, docs, mapping, DEVICE) for group, docs in cases.items()}
        print("Physical rank-capacity natural score", role, {k: (len(v), sum(x["rare_tokens"] for x in v))
                                                           for k, v in results[role].items()}, flush=True)
        del model
        gc.collect()
    raw, summary = [], []
    for group, c in results[ARM].items():
        peers = {role: results[role][group] for role in (BASE, TEACHER)}
        for i, row in enumerate(c):
            if not all(tuple(row[k] for k in ("id", "tokens", "rare_tokens")) == tuple(a[i][k] for k in ("id", "tokens", "rare_tokens"))
                       for a in peers.values()):
                raise ValueError("Physical capacity comparison lost exact document or token pairing")
            raw.append({"cohort": group, **row, **{f"{k}_nll": v[i]["nll"] for k, v in peers.items()},
                        **{f"{k}_rare_nll": v[i]["rare_nll"] for k, v in peers.items()}})
    for group in (*cases, "pooled_exposed"):
        rows = [x for x in raw if x["cohort"] == group or (group == "pooled_exposed" and x["cohort"].endswith("_exposed"))]
        for scope, prefix in (("natural_full", ""), ("true_rare_targets", "rare_")):
            active = [r for r in rows if r[f"{prefix}tokens"]]
            if not active:
                continue
            def take(key):
                return [{"id": x["id"], "tokens": x[f"{prefix}tokens"], "nll": x[key]} for x in active]
            for role in (BASE, TEACHER):
                _, r, lo, hi = relative(take(f"{prefix}nll"), take(f"{role}_{prefix}nll"))
                summary.append({"cohort": group, "view": scope, "reference": role, "documents": len(active),
                                "targets": sum(x[f"{prefix}tokens"] for x in active), "relative_pct": r, "lower_pct": lo, "upper_pct": hi})
    csv_save(OUT / "per_document.csv", raw)
    csv_save(OUT / "summary.csv", summary)
    upper = {r["cohort"]: r["upper_pct"] for r in summary if r["reference"] == BASE and r["view"] == "natural_full"}
    criteria = {key: upper[key] <= threshold for key, threshold in FIELDS.items()}
    decision = {"passed_to_old_strict": all(criteria.values()), "conditions": criteria, "anchored_uppers": {k: upper[k] for k in FIELDS},
                "candidate_parameters": record["candidate"]["parameters"], "protocol_sha256": sha256(lock),
                "summary_sha256": sha256(OUT / "summary.csv")}
    save(OUT / "decision.json", decision)
    print("Independent rank96 capacity decision", decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    prepare() if args.action == "freeze" else run()
