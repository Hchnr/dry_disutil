"""Audit the sealed C4-train rank-128 artifact and optional post-fit development exposure."""

import argparse
from collections import defaultdict
from unittest.mock import patch

from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
import audit_olmo32b_rank128_conditional_tail as physical
import describe_olmo32b_rank128_natural_overlap as overlap
import olmo32b_rank128_c4_tail as trial


def development_groups():
    task = "wiki_pg19_validation"
    tokenizer = Tokenizer.from_file(str(trial.conditional.CONTROL / "tokenizer.json"))
    protocol = trial.shared.PROTOCOL
    context = trial.shared.task_inputs(trial.shared.TASKS[task], task, tokenizer, protocol, protocol, None)
    windows = trial.REPORT / "natural_fit_windows.json"
    construction = trial.base.read(trial.REPORT / "construction.json")
    if trial.shared.sha256(windows) != construction["natural_fit_windows_sha256"]:
        raise ValueError("The train overlap groups require already sealed construction targets")
    selected = {item["target"] for item in trial.base.read(windows)}
    hits = defaultdict(int)
    for batch in context:
        for row in batch.rows:
            hits[row.item] += sum(target in selected for target in row.targets)
    folders = {"nested": trial.conditional.CONTROL_REPORT,
               "posterior": trial.conditional.REPORT / trial.conditional.ROLES[0],
               "c4": trial.REPORT / trial.ROLE}
    inventory, hashes = {}, {}
    for name, folder in folders.items():
        path = folder / "development" / f"{task}.jsonl"
        inventory[name] = {row["id"]: row for row in read_jsonl(path)}
        hashes[name] = trial.shared.sha256(path)
    if len(set(hashes.values())) != len(folders):
        raise ValueError("The archived nested, FIT-only, and C4 scores must be distinct receipts for this comparison")
    if not all(set(items) == set(hits) for items in inventory.values()):
        raise ValueError("The original PG-19 inventories do not align")
    groups = {}
    for label, keys in (("with_c4_train_id_hits", [k for k, v in hits.items() if v]),
                        ("without_c4_train_id_hits", [k for k, v in hits.items() if not v])):
        if any({items[k]["tokens"] for items in inventory.values()} != {inventory["nested"][k]["tokens"]} for k in keys):
            raise ValueError("The original PG-19 paired token counts differ")
        groups[label] = {
            "documents": len(keys), "positions": sum(inventory["nested"][k]["tokens"] for k in keys),
            "hits": sum(hits[k] for k in keys),
            "c4_minus_nested_nll": sum(inventory["c4"][k]["nll"] - inventory["nested"][k]["nll"] for k in keys),
            "c4_minus_posterior_nll": sum(inventory["c4"][k]["nll"] - inventory["posterior"][k]["nll"] for k in keys),
        }
    trial.shared.save(trial.REPORT / "development_pg19_train_hit_groups.json", {
        "windows_sha256": construction["natural_fit_windows_sha256"], "score_sha256": hashes, "groups": groups,
    })
    print(groups, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("physical", "development-overlap", "development-groups"))
    args = parser.parse_args()
    if args.stage == "development-groups":
        development_groups()
    else:
        with patch.multiple(trial.conditional, REPORT=trial.REPORT, OUT=trial.OUT, ROLES=trial.ROLES):
            if args.stage == "physical":
                physical.torch.set_num_threads(5)
                physical.run()
            else:
                overlap.run()
