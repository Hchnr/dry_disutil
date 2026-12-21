"""Fresh same-budget BF16 comparison of the one six-term artifact and the four-term anchor."""

import argparse
import bisect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

import confirm_qwen15b_basis_anchored_context as utility
from export_qwen15b_six_term_tail_residual import ARM, FOUR, REPORT, WORK
import replay_qwen15b_packed_tail_natural as replay
from score_qwen15b_split_tail_directions import REPORT as SPLIT, normalize
from score_qwen15b_vocab_subspace import model_for, read, token_hash
import score_qwen15b_packed_tail_natural as four

from drydistill.eval_data import sha256
from drydistill.qwen_packed_tail_residual import restore_packed_tail
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat, restore_six_term_tail


OUT = REPORT / "fresh_natural_tail"
SALT = "qwen15b-adaptive-six-term-fresh-natural-tail-v1"
BASE = four.ARM
FOUR_RAW_WORK = four.WORK
PREVIOUS = FOUR / "fresh_natural_tail/protocol.json"
OLD_800 = FOUR / "strict_prior_natural/protocol.json"


def publication_exclusions(tokenizer):
    previous = read(PREVIOUS)
    used_indexes, used_texts = {}, set()
    tables = {}
    evidence = {str(PREVIOUS): sha256(PREVIOUS), str(OLD_800): sha256(OLD_800)}
    for key, group in previous["new_opus"]["cohorts"].items():
        pair = group["publication"]["pair"]
        lang = key.split("_", 1)[0]
        publication = Path(group["publication"]["file"])
        if pair not in tables:
            if sha256(publication) != group["publication"]["sha256"]:
                raise ValueError("Old fresh 256 publication changed")
            table = pq.ParquetFile(publication)
            offsets = [0]
            for i in range(table.num_row_groups):
                offsets.append(offsets[-1] + table.metadata.row_group(i).num_rows)
            tables[pair] = table, offsets, {}
            used_indexes[pair] = set()
        table, offsets, cache = tables[pair]
        for row in group["documents"]:
            text = []
            for index in row["source_row_ids"]:
                group_index = bisect.bisect_right(offsets,index) - 1
                if group_index not in cache:
                    cache[group_index] = table.read_row_group(group_index, columns=["translation"]).column(0).to_pylist()
                surfaces = cache[group_index][index - offsets[group_index]]
                text.append(surfaces[lang].strip())
                used_texts.update(normalize(value) for value in surfaces.values())
                used_indexes[pair].add(index)
            tokens = tokenizer.encode("\n".join(text), add_special_tokens=False).ids[:512]
            if token_hash(tokens) != row["token_sha256"]:
                raise ValueError("The previous frozen 256 sample cannot be independently reconstructed")
    return used_texts, used_indexes, evidence


def prepare_new():
    candidate, anchor = read(REPORT / "construction.json"), read(FOUR / "construction.json")
    teacher = read(FOUR / "plan.json")["teacher"]
    base_path = Path(candidate["path"])
    tokenizer = Tokenizer.from_file(str(base_path / "tokenizer.json"))
    mapping = read(base_path / "mapping.json")
    prior_text, prior_rows, references = publication_exclusions(tokenizer)
    known = four.historical_opus
    def known_plus_256(tok):
        text, indices, refs = known(tok)
        for pair,data in prior_rows.items():
            indices[pair].update(data)
        return text | prior_text, indices, {**refs, **references}
    with patch.multiple(four, WORK=FOUR_RAW_WORK, historical_opus=known_plus_256):
        cases, opus = four.choose_opus(tokenizer, mapping)
    old_hosts = utility.old_c4_hosts_and_texts
    archives = sorted({*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                       *SPLIT.parent.glob("qwen15b_*/strict_prior_natural/protocol.json"), PREVIOUS})
    def excluded_c4():
        hosts,texts,refs = old_hosts()
        for study in archives:
            for r in read(study).get("new_c4", {}).get("records", []):
                hosts.add(r["host"])
                texts.add(r["text_sha256"])
            refs[str(study)] = sha256(study)
        return hosts,texts,refs
    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=64, old_c4_hosts_and_texts=excluded_c4):
        cases["c4_ordinary"], c4 = utility.c4_data(tokenizer, read(SPLIT / "plan.json"))
    extra = (Path(__file__), Path(four.__file__), Path(replay.__file__), REPORT / "plan.json", REPORT / "summary.json",
             REPORT / "construction.json", REPORT / "export_protocol.json", FOUR / "construction.json", FOUR / "static_audit.json",
             PREVIOUS, OLD_800, Path("src/drydistill/qwen_packed_tail_residual.py"), Path("src/drydistill/qwen_six_term_tail_residual.py"))
    plan = {"source_sha256": {str(f):sha256(f) for f in extra}, "new_opus": opus, "new_c4": c4,
            "candidate": candidate, "anchor": anchor, "teacher": teacher,
            "known_prior_four_term_frozen_raw_rows_excluded": {k:len(v) for k,v in prior_rows.items()},
            "unmodified_prior_800": sha256(OLD_800),
            "primary": "Use genuine next-token tail events in newly disjoint RU/ZH natural documents. Paired whole-document pooled "
                       "upper below zero against actual four-term same-persisted-byte baseline; both exposed language points "
                       "negative; ordinary AR and C4 paired upper at most 0.25%. True rare NLL is separately reported. "
                       "This mechanistic holdout does not substitute for the original all-domain gates.",
            "data_scope": "Neither the 256 raw prior items nor any known 800 old paragraphs are reused. No score-driven "
                          "variant or document selection."}
    return plan, cases, mapping


def controls(args, role):
    net = model_for(args, role)
    if role == BASE:
        net = restore_packed_tail(net)
        audit = read(FOUR / "static_audit.json")
        if fingerprint_bfloat(net.lm_head.directions) != audit["dictionary_bfloat16_sha256"]:
            raise ValueError("Four-term comparison did not rebuild the original GPU7 dictionary")
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    def six_runtime(net):
        return restore_six_term_tail(net, read(REPORT / "construction.json")["cpu_dictionary_sha256"])
    with patch.multiple(four, ARM=ARM, BASE=BASE, REPORT=REPORT, OUT=OUT, WORK=WORK, SALT=SALT,
                        model_for=controls, restore_packed_tail=six_runtime,
                        prepare=prepare_new if args.action == "freeze" else replay.prepare_replay):
        four.run(SimpleNamespace(action=args.action, work=WORK, device="cuda:7"))
