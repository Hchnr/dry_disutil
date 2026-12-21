"""New genuine rare-target comparison of one eight-term artifact and the six-term model."""

import argparse
import bisect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

import confirm_qwen15b_basis_anchored_context as utility
from export_qwen15b_eight_term_tail_residual import ARM, FOUR, REPORT, SIX, WORK
from export_qwen15b_six_term_tail_residual import ARM as BASE
import replay_qwen15b_packed_tail_natural as replay
from score_qwen15b_split_tail_directions import REPORT as SPLIT, normalize
from score_qwen15b_vocab_subspace import model_for, read, token_hash
import score_qwen15b_packed_tail_natural as scoring

from drydistill.eval_data import sha256
from drydistill.qwen_eight_term_tail_residual import restore_eight_term_tail
from drydistill.qwen_six_term_tail_residual import restore_six_term_tail


OUT = REPORT / "fresh_natural_tail"
SALT = "qwen15b-adaptive-eight-term-fresh-natural-tail-v1"
PREVIOUS = [FOUR / "fresh_natural_tail/protocol.json", SIX / "fresh_natural_tail/protocol.json"]
RAW_POOL = scoring.WORK


def old_publication_rows(tokenizer):
    words, by_pair, cached = set(), {}, {}
    refs = {str(p):sha256(p) for p in (*PREVIOUS, SIX / "strict_prior_natural/protocol.json")}
    for path in PREVIOUS:
        older = read(path)
        for name, cohort in older["new_opus"]["cohorts"].items():
            pair = cohort["publication"]["pair"]
            language = name.split("_", 1)[0]
            if pair not in cached:
                file = Path(cohort["publication"]["file"])
                if sha256(file) != cohort["publication"]["sha256"]:
                    raise ValueError("One prior exact public row file changed")
                data = pq.ParquetFile(file)
                offsets = [0]
                for j in range(data.num_row_groups):
                    offsets.append(offsets[-1] + data.metadata.row_group(j).num_rows)
                cached[pair] = data, offsets, {}
                by_pair[pair] = set()
            data, offsets, row_groups = cached[pair]
            for row in cohort["documents"]:
                originals = []
                for i in row["source_row_ids"]:
                    group = bisect.bisect_right(offsets,i) - 1
                    if group not in row_groups:
                        row_groups[group] = data.read_row_group(group, columns=["translation"]).column(0).to_pylist()
                    entry = row_groups[group][i-offsets[group]]
                    originals.append(entry[language].strip())
                    words.update(normalize(field) for field in entry.values())
                    by_pair[pair].add(i)
                ids = tokenizer.encode("\n".join(originals), add_special_tokens=False).ids[:512]
                if token_hash(ids) != row["token_sha256"]:
                    raise ValueError("Older known natural sample no longer matches pinned token representation")
    return words, by_pair, refs


def prepare_new():
    artifact = read(REPORT / "construction.json")
    six = read(SIX / "construction.json")
    teacher = read(FOUR / "plan.json")["teacher"]
    folder = Path(artifact["path"])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    mapping = read(folder / "mapping.json")
    past_words, past_ids, evidence = old_publication_rows(tok)
    prior_opus = scoring.historical_opus
    def history(tok):
        texts, indexes, r = prior_opus(tok)
        for pair, previous in past_ids.items():
            indexes[pair].update(previous)
        return texts | past_words, indexes, {**r, **evidence}
    with patch.multiple(scoring, WORK=RAW_POOL, EXPOSED=64, historical_opus=history):
        cases, notes = scoring.choose_opus(tok, mapping)
    hits = sum(x["approximate_target_hits"] for key,value in notes["cohorts"].items() if key.endswith("_exposed") for x in value["documents"])
    if hits < 128 or len(cases["ru_exposed"]) != 64 or len(cases["zh_exposed"]) != 64:
        raise ValueError("Bounded new true-tail exposure missed its prespecified coverage")
    actual_old_c4 = utility.old_c4_hosts_and_texts
    catalogs = sorted({*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                       *SPLIT.parent.glob("qwen15b_*/strict_prior_natural/protocol.json"), *PREVIOUS})
    def deny_c4():
        hosts,texts, refs = actual_old_c4()
        for path in catalogs:
            for r in read(path).get("new_c4",{}).get("records",[]):
                hosts.add(r["host"])
                texts.add(r["text_sha256"])
            refs[str(path)] = sha256(path)
        return hosts,texts,refs
    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=64, old_c4_hosts_and_texts=deny_c4):
        cases["c4_ordinary"], c4 = utility.c4_data(tok, read(SPLIT / "plan.json"))
    sources = (Path(__file__), REPORT/"plan.json", REPORT/"construction.json", REPORT/"static_eight_against_six.json",
               SIX/"construction.json", Path(scoring.__file__), Path(replay.__file__), *PREVIOUS,
               SIX/"strict_prior_natural/protocol.json", Path("src/drydistill/qwen_eight_term_tail_residual.py"),
               Path("src/drydistill/qwen_six_term_tail_residual.py"))
    lock = {"source_sha256": {str(p):sha256(p) for p in sources}, "new_opus": notes, "new_c4": c4,
            "candidate": artifact,"anchor": six,"teacher": teacher,
            "older_score_publication_rows_excluded": {key:len(values) for key,values in past_ids.items()},
            "predeclared_true_exposed_positions_at_least":128, "actual_frozen_exposed_target_positions":hits,
            "primary": "New natural 64-document true-tail RU and ZH only. Require pooled exposed whole-document PPL paired "
                       "upper <0 against same-persisted-byte six-term anchor, both language full-document points below 0, "
                       "and ordinary AR/C4 paired upper <=0.25%. Do not modify teacher +2% strict gate or reevaluate strict if not all pass.",
            "scope": "Full teacher and actual same-device six-term control. Original study 256+256 and the earlier 800 sources "
                     "excluded. No fitting, residual axis selection, or format changes after scores."}
    return lock,cases,mapping


def controls(args, role):
    net = model_for(args, role)
    if role==BASE:
        net = restore_six_term_tail(net, read(SIX/"construction.json")["cpu_dictionary_sha256"])
    return net


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    args=parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    def eight(net):
        return restore_eight_term_tail(net,read(REPORT/"construction.json")["cpu_dictionary_sha256"])
    with patch.multiple(scoring,ARM=ARM,BASE=BASE,REPORT=REPORT,OUT=OUT,WORK=WORK,SALT=SALT,model_for=controls,
                        restore_packed_tail=eight,prepare=prepare_new if args.action=="freeze" else replay.prepare_replay):
        scoring.run(SimpleNamespace(action=args.action,work=WORK,device="cuda:7"))
