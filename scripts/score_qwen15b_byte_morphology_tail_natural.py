"""Freeze and evaluate natural exposure to newly added same-script byte parents."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import confirm_qwen15b_basis_anchored_context as utility
from export_qwen15b_morphology_tail_residual import ARM as BASE, REPORT as LEGACY
from export_qwen15b_byte_morphology_tail_residual import ARM, REPORT, WORK, restore_byte_tail
import replay_qwen15b_packed_tail_natural as replay
import score_qwen15b_eight_term_tail_natural as earlier
from score_qwen15b_morphology_tail_natural import FRESH_PROTOCOLS, membership, restore as restore_legacy
import score_qwen15b_packed_tail_natural as scorer
from score_qwen15b_split_tail_directions import REPORT as SPLIT
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save


OUT = REPORT / "fresh_natural_tail"
SALT = "qwen15b-byte-morphology-new-parent-natural-v1"
SOURCE_LIMIT = 384
EXPOSED = 32
PREVIOUS = [*FRESH_PROTOCOLS, LEGACY / "fresh_natural_tail/protocol.json"]


def newly_changed(candidate, anchor):
    new = membership(Path(candidate["path"]))
    prior = membership(Path(anchor["path"]))
    count = new["physical_size"]
    return {"physical_size": count, "tail_to_prototype": [n if p < count else 0 for n, p in
                                                        zip(new["tail_to_prototype"], prior["tail_to_prototype"], strict=True)]}


def prepare():
    candidate, old = read(REPORT / "construction.json"), read(LEGACY / "construction.json")
    teacher = read(REPORT / "plan.json")["teacher"]
    path = Path(candidate["path"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    measured = newly_changed(candidate, old)
    with patch.multiple(earlier, PREVIOUS=PREVIOUS, SIX=LEGACY):
        already_seen, old_rows, archives = earlier.old_publication_rows(tok)
    historical = scorer.historical_opus

    def excluded(tokenizer):
        words, ids, refs = historical(tokenizer)
        for pair, earlier_lines in old_rows.items():
            ids[pair].update(earlier_lines)
        return words | already_seen, ids, {**refs, **archives}

    source = (Path(__file__), Path(scorer.__file__), Path(earlier.__file__), Path(replay.__file__), REPORT / "construction.json",
              REPORT / "full_vocab_weight_scout.json", REPORT / "plan.json", LEGACY / "construction.json", *PREVIOUS)
    rule = {"source_sha256": {str(p): sha256(p) for p in source}, "candidate": candidate, "anchor": old, "teacher": teacher,
            "selection": "From fixed independent source ordering, require 32 natural RU docs and 32 natural ZH docs with true newly "
                         "changed parent targets, 24 no-new-parent controls per respective language, 32 ordinary AR and 64 ordinary C4. "
                         "No switch to covered old parent rows to satisfy the sample count. Freeze exact tokens before scores.",
            "max_source_row_groups_per_language": SOURCE_LIMIT, "ordinary_guard": "+0.25% maximum AR/C4 upper versus fixed earlier morphology",
            "primary": "Both exposed language points improving and pooled full-doc 95% relative PPL upper below zero versus fixed earlier morphology."
                       " The original teacher strict +2% applies on its 10 cohorts only after fresh passage."}
    preregistration = OUT / "preregistered_selection.json"
    if preregistration.exists() and read(preregistration) != rule:
        raise ValueError("The predeclared byte-parent natural selection changed")
    if not preregistration.exists():
        save(preregistration, rule)
    try:
        with patch.multiple(scorer, WORK=earlier.RAW_POOL, EXPOSED=EXPOSED, MAX_GROUPS=SOURCE_LIMIT, historical_opus=excluded):
            cases, notes = scorer.choose_opus(tok, measured)
    except ValueError as failure:
        save(OUT / "source_feasibility.json", {"selection_sha256": sha256(preregistration), "candidate_scored": False,
                                              "failure": str(failure), "continued_to_older_quality": False})
        raise
    prior_c4 = utility.old_c4_hosts_and_texts
    catalogs = sorted({*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                       *SPLIT.parent.glob("qwen15b_*/strict_prior_natural/protocol.json"), *PREVIOUS})

    def ignored_c4():
        hosts, texts, refs = prior_c4()
        for p in catalogs:
            for row in read(p).get("new_c4", {}).get("records", []):
                hosts.add(row["host"])
                texts.add(row["text_sha256"])
            refs[str(p)] = sha256(p)
        return hosts, texts, refs

    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=64, old_c4_hosts_and_texts=ignored_c4):
        cases["c4_ordinary"], c4 = utility.c4_data(tok, read(SPLIT / "plan.json"))
    return {**rule, "new_opus": notes, "new_c4": c4, "selection_sha256": sha256(preregistration)}, cases, measured


def frozen():
    record, cases, _ = replay.prepare_replay()
    return record, cases, newly_changed(record["candidate"], record["anchor"])


def native(args, role):
    model = model_for(args, role)
    return restore_legacy(model) if role == BASE else model


def restore(net):
    item = read(REPORT / "construction.json")
    tok = Tokenizer.from_file(str(Path(item["path"]) / "tokenizer.json"))
    return restore_byte_tail(net, tok, item["cpu_dictionary_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(scorer, ARM=ARM, BASE=BASE, WORK=WORK, REPORT=REPORT, OUT=OUT, SALT=SALT, model_for=native,
                        restore_packed_tail=restore, prepare=prepare if args.action == "freeze" else frozen):
        scorer.run(SimpleNamespace(action=args.action, work=WORK, device="cuda:7"))
