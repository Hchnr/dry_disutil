"""Count how often each frozen row mask removes an original final token on WMT24++."""

import argparse
import json
from collections import Counter
from pathlib import Path

from olmo_bpe_weight_trim import normalized_inputs, source_plan
from prepare_olmo_bpe_visibility import non_ascii_byte_ids
from report_query_frontier import save as save_table
from tokenizers import Tokenizer


def run(plan_path):
    plan = source_plan(plan_path)
    original = Path(plan["models"]["teacher"]["path"]) / "tokenizer.json"
    graph = json.loads(original.read_text())
    non_ascii = non_ascii_byte_ids(graph)
    tokenizer = Tokenizer.from_file(str(original))
    removed = {}
    for name, case in plan["models"].items():
        receipt = Path(case["path"]) / "mapping.json"
        if case["reindexed"]:
            removed[name] = set(json.loads(receipt.read_text())["removed_teacher_ids"])
    rows = []
    for lang, corpus in plan["corpora"].items():
        spans = normalized_inputs(Path(corpus["path"]), plan["byte_limit"])
        counts = Counter(token for entry in tokenizer.encode_batch(list(spans.values()), add_special_tokens=False)
                         for token in entry.ids)
        all_tokens = sum(counts.values())
        non_ascii_tokens = sum(counts[i] for i in non_ascii)
        for name, hidden in removed.items():
            hits = sum(counts[i] for i in hidden)
            non_ascii_hits = sum(counts[i] for i in hidden & non_ascii)
            rows.append({"locale": lang, "name": name, "original_tokens": all_tokens,
                         "original_non_ascii_tokens": non_ascii_tokens, "removed_vocab_types": len(hidden),
                         "removed_non_ascii_types": len(hidden & non_ascii), "removed_original_tokens": hits,
                         "removed_original_non_ascii_tokens": non_ascii_hits,
                         "removed_original_percent": 100 * hits / all_tokens})
    save_table(plan_path.parent / "removed_exposure.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo3_bpe_wmt24pp/plan.json"))
    run(parser.parse_args().plan)
