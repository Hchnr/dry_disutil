"""Audit compressed input and target occurrences in the scored Wiki-40B documents."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from eval_olmo_vocab_tail_radius import table
from eval_olmo_vocab_tail_sides import ROOT as PRIOR
from eval_olmo_vocab_tail_sides import TEACHER, read
from olmo_bpe_weight_trim import normalized_inputs
from score_olmo_vocab_tail_multilingual import LOCK, ROOT, protocol
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import paired_ppl
from drydistill.eval_run import save


def run():
    plan = protocol()
    receipt = read(ROOT / "receipt.json")
    if receipt["protocol_sha256"] != sha256(LOCK):
        raise ValueError("The score report belongs to another frozen cohort")
    tail = set(read(PRIOR / "plan.json")["selected_ids"])
    tok = Tokenizer.from_file(str(TEACHER / "tokenizer.json"))
    eos = int(read(TEACHER / "config.json")["eos_token_id"])
    count = defaultdict(dict)
    with (ROOT / "paired.csv").open() as file:
        for row in csv.DictReader(file):
            count[row["locale"], row["id"]][row["name"]] = {
                "id": row["id"], "tokens": int(row["tokens"]), "nll": float(row["nll"])}
    records = []
    for locale, item in plan["corpora"].items():
        docs = normalized_inputs(Path(item["path"]), plan["byte_limit"])
        tokenized = tok.encode_batch(list(docs.values()), add_special_tokens=False)
        grouped = {True: [], False: []}
        hits = targets = positions = 0
        for (key, _), seq in zip(docs.items(), tokenized, strict=True):
            tokens = seq.ids
            scores = count[locale, key]
            if any(row["tokens"] != len(tokens) for row in scores.values()):
                raise ValueError(f"Changed scores for {key}")
            incoming = sum(t in tail for t in [eos, *tokens[:-1]])
            outgoing = sum(t in tail for t in tokens)
            grouped[bool(incoming or outgoing)].append(scores)
            hits += incoming
            targets += outgoing
            positions += len(tokens)
        for touched, docs in grouped.items():
            if not docs:
                continue
            current, baseline = ([r[x] for r in docs] for x in ("input", "head"))
            draw = 100 * (paired_ppl(current, baseline, 10000, np.random.default_rng(2026121945)) - 1)
            estimate = sum(a["nll"] - b["nll"] for a, b in zip(current, baseline, strict=True))
            delta = 100 * np.expm1(estimate / sum(a["tokens"] for a in current))
            records.append({"locale": locale, "touched": touched, "documents": len(docs),
                            "locale_target_tokens": positions, "locale_input_hits": hits,
                            "locale_target_hits": targets, "input_minus_head_ppl_percent": delta,
                            "lower": float(np.quantile(draw, .025)), "upper": float(np.quantile(draw, .975))})
    table(ROOT / "exposure.csv", records)
    save(ROOT / "exposure_provenance.json",
         {"plan_sha256": sha256(LOCK), "script_sha256": sha256(__file__), "paired_sha256": sha256(ROOT / "paired.csv"),
          "report_sha256": sha256(ROOT / "exposure.csv"), "groups": len(records),
          "rule": "A document is exposed if any one input or target token falls in the same frozen low-rank set."})


if __name__ == "__main__":
    run()
