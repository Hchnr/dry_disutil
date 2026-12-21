"""Audit stored embedding references and held-out tail exposure post hoc."""

import csv
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from eval_olmo_vocab_paired_parent import FRESH, LOCK, OUT, RECEIPT, ROOT, digest, locked, read, verify
from safetensors.torch import load_file
from tokenizers import Tokenizer

from drydistill.eval_run import save
from drydistill.olmo_vocab_paired_parent import SECOND_PARENT


def normalize(text):
    if "\ufffd" in text or not any(c.isprintable() and not c.isspace() for c in text):
        return ""
    return unicodedata.normalize("NFKC", text).casefold().strip()


def relationship(left, right):
    if not left or not right:
        return "non_text"
    if left == right:
        return "same_normalized"
    short, long = sorted((left, right), key=len)
    if len(short) >= 3 and (long.startswith(short) or long.endswith(short)):
        return "prefix_or_suffix"
    return "other"


def audit():
    plan, receipt = locked(), read(RECEIPT)
    verify(LOCK, receipt["plan_sha256"])
    names = ("embedding_parent.safetensors", SECOND_PARENT)
    for name in (*names, "mapping.json"):
        verify(OUT / name, receipt["sha256"][name])
    logical = np.argsort(read(OUT / "mapping.json")["logical_rows"])
    selected = plan["selected_ids"]
    if not np.array_equal(logical[-len(selected):], selected):
        raise ValueError("The selected token IDs changed order")
    tokenizer = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    text = [normalize(tokenizer.decode([i], skip_special_tokens=False)) for i in range(len(logical))]
    summaries, overlaps = {}, []
    for name in names:
        data = load_file(OUT / name)
        refs = logical[data["parents"].numpy()]
        gains = data["gain"].float().numpy()
        relations = [relationship(text[x], text[y]) for x, y in zip(selected, refs, strict=True)]
        overlaps.append(np.isin(relations, ("same_normalized", "prefix_or_suffix")))
        summaries[name] = {
            "relationship_counts": dict(Counter(relations)),
            "nonzero_gains": int(np.count_nonzero(gains)),
            "unique_references_with_nonzero_gain": int(np.unique(refs[gains != 0]).size),
            "gain_p05_p50_p95": np.quantile(gains, [.05, .5, .95]).tolist(),
        }
    scores = defaultdict(dict)
    raw = ROOT / "per_document.csv"
    control, paired = "single_rank384", "paired_rank384"
    with raw.open() as stream:
        for row in csv.DictReader(stream):
            if row["cohort"] == FRESH and row["role"] in (control, paired):
                scores[row["id"]][row["role"]] = float(row["nll"])
    tail = set(selected)
    documents = [row["id"] for row in plan["c4"]["records"] if tail.isdisjoint(row["ids"])]
    if any(scores[key][control] != scores[key][paired] for key in documents):
        raise ValueError("A document without compressed inputs changed")
    first, second = overlaps
    save(ROOT / "distribution.json", {
        "plan_sha256": digest(LOCK), "construction_sha256": digest(RECEIPT),
        "tokenizer_sha256": digest(OUT / "tokenizer.json"), "per_document_sha256": digest(raw),
        "counts_are_posthoc": True, "compressed_rows": len(selected), "references": summaries,
        "second_matches_when_first_does_not": int(np.count_nonzero(second & ~first)),
        "both_match": int(np.count_nonzero(second & first)),
        "new_c4_documents_without_compressed_input_equal_nll": documents,
    })


if __name__ == "__main__":
    audit()
