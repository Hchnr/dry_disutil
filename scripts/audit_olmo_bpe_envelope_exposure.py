"""Attribute paired OPUS NLL changes by realized additional ASCII fragmentation."""

import math
from collections import Counter
from pathlib import Path

from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import normalized_inputs, source_plan
from report_olmo_bpe_joint import scores

from drydistill.bpe_visibility import VisibleBPE
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ROOT = Path("reports/query_compact/olmo3_bpe_context_envelope/opus_validation")


def main():
    plan = source_plan(ROOT / "plan.json")
    locked_paths = {name: Path(plan["models"][name]["path"]) for name in ("ascii", "anchor")}
    for name, folder in locked_paths.items():
        locked = plan["models"][name]["files"]
        for key in ("mapping.json", "merge_graph.json", "visibility.json"):
            if file_hash(folder / key) != locked[key]:
                raise ValueError(f"Scored tokenization changed: {name}/{key}")
    candidate, anchor = (VisibleBPE.from_pretrained(locked_paths[n]) for n in ("ascii", "anchor"))
    old, new = [set(read_json(locked_paths[n] / "mapping.json")["removed_teacher_ids"]) for n in ("anchor", "ascii")]
    if not old < new:
        raise ValueError("The deployed new vocabulary is not a strict subset")
    additional = new - old
    rows = scores(ROOT / "per_document.csv")
    result = {}
    for locale, spec in plan["corpora"].items():
        texts = normalized_inputs(Path(spec["path"]), plan["byte_limit"])
        order = list(texts)
        paired = {arm: {row["id"]: row for row in rows[arm, locale]} for arm in ("ascii", "anchor")}
        groups, high = {}, Counter()
        ids = [tokenizer.encode_batch(list(texts.values()), add_special_tokens=False)
               for tokenizer in (anchor, candidate)]
        for doc, a, b in zip(order, *ids, strict=True):
            old_ids = [anchor.student_to_graph_ids[i] for i in a.ids]
            new_ids = [candidate.student_to_graph_ids[i] for i in b.ids]
            before, after = (paired[n][doc] for n in ("anchor", "ascii"))
            if [len(old_ids), len(new_ids)] != [before["tokens"], after["tokens"]]:
                raise ValueError(f"Retokenization length differs from actual scoring: {locale}/{doc}")
            if before["bytes"] != after["bytes"] or after["bytes"] != len(texts[doc].encode()):
                raise ValueError(f"The exact paired source bytes differed: {locale}/{doc}")
            changed = old_ids != new_ids
            group = groups.setdefault("changed" if changed else "unchanged", Counter())
            group.update(documents=1, bytes=before["bytes"], old_tokens=len(old_ids), new_tokens=len(new_ids),
                         old_nll=before["nll"], delta_nll=after["nll"] - before["nll"])
            high.update(i for i in old_ids if i in additional)
        for group in groups.values():
            group["relative_bpb_percent"] = 100 * group["delta_nll"] / group["old_nll"]
            group["bpb_delta"] = group["delta_nll"] / (group["bytes"] * math.log(2))
        result[locale] = {"groups": groups, "removed_id_occurrences": high.total(),
                          "distinct_removed_ids_used": len(high), "top_removed_ids": high.most_common(10)}
    dump(ROOT / "tokenization_exposure.json", {"descriptive_posthoc_only": True, "plan_sha256": file_hash(ROOT / "plan.json"),
         "score_sha256": file_hash(ROOT / "per_document.csv"), "extra_removed_count": len(additional), "cohorts": result})
    for locale, item in result.items():
        print(locale, item["groups"], flush=True)


if __name__ == "__main__":
    main()
