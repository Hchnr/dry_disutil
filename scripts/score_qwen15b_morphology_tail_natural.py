"""Naturally occurring lexical-parent exposure on a new fixed set of source rows."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

import confirm_qwen15b_basis_anchored_context as utility
from export_qwen15b_eight_term_tail_residual import ARM as BASE, FOUR, SIX
from export_qwen15b_morphology_tail_residual import ARM, EIGHT, REPORT, WORK
import replay_qwen15b_packed_tail_natural as replay
import score_qwen15b_eight_term_tail_natural as earlier
import score_qwen15b_packed_tail_natural as scorer
from score_qwen15b_split_tail_directions import REPORT as SPLIT
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256
from drydistill.qwen_eight_term_tail_residual import decode_eight, restore_eight_term_tail
from drydistill.qwen_morphology_tail_residual import PARENT, restore_morphology_tail


OUT = REPORT / "fresh_natural_tail"
SALT = "qwen15b-morphology-parent-natural-tail-v1"
FRESH_PROTOCOLS = [folder / "fresh_natural_tail/protocol.json" for folder in (FOUR, SIX, EIGHT)]


def membership(path):
    info = read(path / "mapping.json")
    factors = load_file(path / "vocabulary.safetensors")
    _, _, amplitudes = decode_eight(factors["coefficients"], factors["basis"])
    uses_parent = (amplitudes[:, -1] == PARENT).tolist()
    count = info["physical_size"]
    # The shared scorer's rare-membership slot is reused to measure exactly the changed output rows.
    return {"physical_size": count, "tail_to_prototype": [row if row >= count and uses_parent[row - count] else 0
                                                        for row in info["tail_to_prototype"]]}


def prepare():
    candidate = read(REPORT / "construction.json")
    baseline = read(EIGHT / "construction.json")
    teacher = read(EIGHT / "plan.json")["teacher"]
    path = Path(candidate["path"])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    measured = membership(path)
    with patch.multiple(earlier, PREVIOUS=FRESH_PROTOCOLS, SIX=EIGHT):
        words, lines, files = earlier.old_publication_rows(tokenizer)
    historical = scorer.historical_opus

    def omit_old(tok):
        text, ids, references = historical(tok)
        for pair, used in lines.items():
            ids[pair].update(used)
        return text | words, ids, {**references, **files}

    with patch.multiple(scorer, WORK=earlier.RAW_POOL, historical_opus=omit_old, EXPOSED=64, MAX_GROUPS=384):
        cases, notes = scorer.choose_opus(tokenizer, measured)
    hits = sum(row["approximate_target_hits"] for cohort in ("ru_exposed", "zh_exposed")
               for row in notes["cohorts"][cohort]["documents"])
    if hits < 128:
        raise ValueError("New natural real lexical-parent targets did not meet the frozen coverage")

    previous_c4 = utility.old_c4_hosts_and_texts
    catalogs = sorted({*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                       *SPLIT.parent.glob("qwen15b_*/strict_prior_natural/protocol.json"), *FRESH_PROTOCOLS})

    def omit_c4():
        hosts, sentences, references = previous_c4()
        for old in catalogs:
            for row in read(old).get("new_c4", {}).get("records", []):
                hosts.add(row["host"])
                sentences.add(row["text_sha256"])
            references[str(old)] = sha256(old)
        return hosts, sentences, references

    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=64, old_c4_hosts_and_texts=omit_c4):
        cases["c4_ordinary"], c4 = utility.c4_data(tokenizer, read(SPLIT / "plan.json"))
    source = (Path(__file__), Path(earlier.__file__), Path(scorer.__file__), Path(replay.__file__), REPORT / "plan.json",
              REPORT / "construction.json", REPORT / "static_against_eight.json", EIGHT / "construction.json",
              Path("src/drydistill/qwen_morphology_tail_residual.py"), *FRESH_PROTOCOLS)
    return {"source_sha256": {str(p): sha256(p) for p in source}, "candidate": candidate, "anchor": baseline,
            "teacher": teacher, "new_opus": notes, "new_c4": c4, "actual_frozen_exposed_target_positions": hits,
            "primary": "64 RU and 64 ZH four-sentence natural publication documents with true next-token targets dereferencing a parent "
                       "in the now-locked model, 24 non-parent control documents each, 64 ordinary Arabic and 64 ordinary C4. "
                       "Require pooled whole-doc exposed upper below zero and each language point improving against unchanged eight; "
                       "ordinary Arabic/C4 paired upper at most +0.25%. Teacher strict all ten stays +2%.",
            "scope": "No text fitted this model. Every scored next token uses the full logical softmax. Older four-, six-, eight-term "
                     "fresh publication rows and known training, holdouts and C4 hosts are excluded. Rare membership refers to the frozen "
                     "lexical-parent output rows. Natural exposure enrichment is a mechanism diagnostic."}, cases, measured


def replay_inputs():
    plan, cases, _ = replay.prepare_replay()
    return plan, cases, membership(Path(plan["candidate"]["path"]))


def load(args, role):
    model = model_for(args, role)
    if role == BASE:
        model = restore_eight_term_tail(model, read(EIGHT / "construction.json")["cpu_dictionary_sha256"])
    return model


def restore(model):
    receipt = read(REPORT / "construction.json")
    tokenizer = Tokenizer.from_file(str(Path(receipt["path"]) / "tokenizer.json"))
    return restore_morphology_tail(model, tokenizer, receipt["cpu_dictionary_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(scorer, ARM=ARM, BASE=BASE, REPORT=REPORT, OUT=OUT, WORK=WORK, SALT=SALT, model_for=load,
                        restore_packed_tail=restore, prepare=prepare if args.action == "freeze" else replay_inputs):
        scorer.run(SimpleNamespace(action=args.action, work=WORK, device="cuda:7"))
