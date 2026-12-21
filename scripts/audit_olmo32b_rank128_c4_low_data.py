"""Verify the physical 4,096-token candidate and exact archived subset membership."""

import argparse
from hashlib import sha256
from unittest.mock import patch

import torch

import audit_olmo32b_rank128_conditional_tail as physical
import describe_olmo32b_rank128_natural_overlap as overlap
import olmo32b_rank128_c4_low_data as trial


def verify_subset():
    plan = trial.base.read(trial.REPORT / "protocol.json")
    construction = trial.base.read(trial.REPORT / "construction.json")
    source = trial.base.read(trial.SOURCE)
    selected_path = trial.REPORT / "natural_fit_windows.json"
    selected = trial.base.read(selected_path)
    ranking_path = trial.REPORT / "selection_fit_only.json"
    ranking = trial.base.read(ranking_path)
    word_ids = [entry["target"] for entry in selected]
    if (len(selected) != len(set(word_ids)) or len(word_ids) != trial.SELECT_IDS
            or construction["natural_fit_total_prefix_tokens"] != trial.PREFIX_CAP
            or construction["unselected_c4_prefixes_forwarded"] != 0
            or not construction["observed_natural_prefixes_equal_selected"]
            or ranking["c4_model_forward_before_selection"] != 0
            or construction["fit_only_selection_sha256"] != trial.shared.sha256(ranking_path)
            or ranking["selected_windows_sha256"] != trial.shared.sha256(selected_path)
            or construction["natural_fit_windows_sha256"] != trial.shared.sha256(selected_path)
            or construction["original_registry_sha256"] != plan["qualified_c4_train_registry_sha256"]
            or word_ids != [row["target"] for row in ranking["ranking"]]):
        raise ValueError("Data budget, forward observations, or selected FIT inputs changed")
    for row in selected:
        alternatives = [item for item in source if item["target"] == row["target"]]
        archived = min(alternatives, key=lambda item: sha256(f"{trial.SALT}/{item['document']}/{item['position']}".encode()).digest())
        if row != archived or len(row["ids"]) != trial.CONTEXT:
            raise ValueError("A forwarded prefix does not match its predeclared archived context")
    trial.shared.save(trial.REPORT / "prefix_subset_audit.json", {
        "construction_sha256": trial.shared.sha256(trial.REPORT / "construction.json"),
        "original_registry_windows": len(source), "original_registry_cpu_only_scan_tokens": plan["prior_c4_cpu_only_scan"],
        "selected_windows": len(selected), "selected_distinct_ids": len(word_ids),
        "c4_model_prefill_tokens": sum(len(w["ids"]) for w in selected),
        "unselected_c4_prefixes_forwarded": 0, "original_fit_positions": construction["archived_fit_positions"],
    })
    print("Subset audit passed", len(selected), "distinct archived prefixes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("physical", "development-overlap"))
    args = parser.parse_args()
    with patch.multiple(trial.conditional, REPORT=trial.REPORT, OUT=trial.OUT, ROLES=trial.ROLES):
        if args.stage == "physical":
            with patch.object(trial.conditional, "CONTROL", trial.MATCHED):
                torch.set_num_threads(5)
                physical.run()
            verify_subset()
        else:
            overlap.run()
