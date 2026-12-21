"""Prospective natural-text test of the newly packed weight-neighbor parents."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

import confirm_qwen15b_basis_anchored_context as utility
from export_qwen15b_morphology_tail_residual import ARM as BASE, REPORT as LEGACY
from export_qwen15b_weight_parent_tail_residual import ARM, REPORT, WORK
import replay_qwen15b_packed_tail_natural as replay
import score_qwen15b_eight_term_tail_natural as earlier
from score_qwen15b_morphology_tail_natural import FRESH_PROTOCOLS, restore as restore_legacy
import score_qwen15b_packed_tail_natural as scorer
from score_qwen15b_split_tail_directions import REPORT as SPLIT
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_weight_parent_tail_residual import decode_weight_parent, restore_weight_parent_tail


OUT = REPORT / "fresh_natural_tail"
SALT = "qwen15b-weight-neighbor-new-parent-natural-v1"
PREVIOUS = [*FRESH_PROTOCOLS, LEGACY / "fresh_natural_tail/protocol.json"]
BYTE_SCOUT = LEGACY.parent / "qwen15b_byte_morphology_tail_residual/fresh_natural_tail"
EXPOSED = 48
MAX_GROUPS = 512


def membership(path):
    table = read(path / "mapping.json")
    arrays = load_file(path / "vocabulary.safetensors")
    _, _, _, introduced = decode_weight_parent(arrays["coefficients"], arrays["basis"])
    mark = introduced.tolist()
    count = table["physical_size"]
    return {"physical_size": count, "tail_to_prototype": [r if r >= count and mark[r - count] else 0
                                                        for r in table["tail_to_prototype"]]}


def byte_scout_rows():
    pair = "en-ru"
    doc = read(BYTE_SCOUT / "preregistered_selection.json")
    failure = read(BYTE_SCOUT / "source_feasibility.json")
    if failure["selection_sha256"] != sha256(BYTE_SCOUT / "preregistered_selection.json") or failure["candidate_scored"]:
        raise ValueError("A previously considered byte source scope no longer matches its record")
    root = earlier.RAW_POOL / "public/manifest.json"
    meta = next(x for x in read(root)["files"] if x["pair"] == pair)
    if meta["sha256"] != sha256(meta["file"]):
        raise ValueError("The earlier Russian source scope would not reproduce")
    parquet = pq.ParquetFile(meta["file"])
    offsets = [0]
    for i in range(parquet.num_row_groups):
        offsets.append(offsets[-1] + parquet.metadata.row_group(i).num_rows)
    old_salt = "qwen15b-byte-morphology-new-parent-natural-v1"
    groups = sorted(range(parquet.num_row_groups), key=lambda i: hashlib.sha256(f"{old_salt}/{pair}/{i}".encode()).digest())
    return [(offsets[i], offsets[i+1]) for i in groups[:doc["max_source_row_groups_per_language"]]]


def prepare():
    candidate, anchor = read(REPORT / "construction.json"), read(LEGACY / "construction.json")
    teacher = read(REPORT / "plan.json")["teacher"]
    folder = Path(candidate["path"])
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    measured = membership(folder)
    with patch.multiple(earlier, PREVIOUS=PREVIOUS, SIX=LEGACY):
        old_words, old_rows, validations = earlier.old_publication_rows(tokenizer)
    byte_ranges = byte_scout_rows()
    known = scorer.historical_opus

    def exclusions(tok):
        text, row_ids, source = known(tok)
        for pair, prior in old_rows.items():
            row_ids[pair].update(prior)
        for lo, hi in byte_ranges:
            row_ids["en-ru"].update(range(lo, hi))
        return text | old_words, row_ids, {**source, **validations}

    src = (Path(__file__), Path(scorer.__file__), Path(earlier.__file__), Path(replay.__file__), REPORT / "construction.json",
           REPORT / "plan.json", REPORT / "full_vocab_weight_scout.json", LEGACY / "construction.json",
           BYTE_SCOUT / "preregistered_selection.json", BYTE_SCOUT / "source_feasibility.json", *PREVIOUS)
    rule = {"source_sha256": {str(p): sha256(p) for p in src}, "candidate": candidate, "anchor": anchor, "teacher": teacher,
            "previous_byte_russian_raw_rows_excluded": sum(hi - lo for lo, hi in byte_ranges),
            "sampling": "48 new RU and 48 new ZH natural sets with a true next token receiving a newly weighted parent, plus 24 per "
                        "language without such hits, 48 ordinary Arabic and 64 ordinary C4. Prefer deterministic independent source "
                        "selection, never score-dependent reranking. Minimum 96 new real exposures. Same full-vocabulary denominator.",
            "primary": "Pooled exposed full-doc 95% relative PPL upper below zero against fixed morphology arm, both RU and ZH "
                       "point estimates improving, ordinary Arabic and C4 each upper ≤+0.25%. Only then open the same old strict +2% protocol."}
    frozen = OUT / "preregistered_selection.json"
    if frozen.exists() and read(frozen) != rule:
        raise ValueError("The new weight-parent selection recipe changed")
    if not frozen.exists():
        save(frozen, rule)
    try:
        with patch.multiple(scorer, WORK=earlier.RAW_POOL, EXPOSED=EXPOSED, MAX_GROUPS=MAX_GROUPS, historical_opus=exclusions):
            cases, opus = scorer.choose_opus(tokenizer, measured)
    except ValueError as failure:
        save(OUT / "source_feasibility.json", {"selection_sha256": sha256(frozen), "candidate_scored": False, "failure": str(failure)})
        raise
    actual_hits = sum(d["approximate_target_hits"] for key, val in opus["cohorts"].items() if key.endswith("_exposed")
                      for d in val["documents"])
    if actual_hits < 96:
        raise ValueError("The frozen new matched tail did not reach the declared coverage")
    prior_c4 = utility.old_c4_hosts_and_texts
    catalogs = sorted({*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                       *SPLIT.parent.glob("qwen15b_*/strict_prior_natural/protocol.json"), *PREVIOUS})

    def old_c4():
        hosts, texts, refs = prior_c4()
        for p in catalogs:
            for old in read(p).get("new_c4", {}).get("records", []):
                hosts.add(old["host"])
                texts.add(old["text_sha256"])
            refs[str(p)] = sha256(p)
        return hosts, texts, refs

    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=64, old_c4_hosts_and_texts=old_c4):
        cases["c4_ordinary"], c4 = utility.c4_data(tokenizer, read(SPLIT / "plan.json"))
    return {**rule, "new_opus": opus, "new_c4": c4, "actual_new_parent_target_positions": actual_hits,
            "selection_sha256": sha256(frozen)}, cases, measured


def frozen_inputs():
    plan, cases, _ = replay.prepare_replay()
    return plan, cases, membership(Path(plan["candidate"]["path"]))


def native(args, role):
    model = model_for(args, role)
    return restore_legacy(model) if role == BASE else model


def restore(model):
    fixed = read(REPORT / "construction.json")
    tok = Tokenizer.from_file(str(Path(fixed["path"]) / "tokenizer.json"))
    return restore_weight_parent_tail(model, tok, fixed["cpu_dictionary_sha256"], fixed["bank_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(scorer, ARM=ARM, BASE=BASE, WORK=WORK, REPORT=REPORT, OUT=OUT, SALT=SALT, model_for=native,
                        restore_packed_tail=restore, prepare=prepare if args.action == "freeze" else frozen_inputs):
        scorer.run(SimpleNamespace(action=args.action, work=WORK, device="cuda:7"))
