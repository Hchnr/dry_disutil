"""Publish aggregate fifth-holdout evidence from verified paired native packets."""

import argparse
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_structured_arithmetic_holdout as panel
from scripts.ifeval_run import sha, write_json

BASELINES = (panel.SMALL, panel.PROJECTED_KEY, panel.LARGER)
CANDIDATES = tuple(panel.CANDIDATE_SLOTS)


def counts(values, groups, subsets):
    return {
        name: {
            "n_tasks": int(mask.sum()),
            "strict_total": int(values[:, mask].sum()),
            "strict_by_wording": {group: int(values[i, mask].sum()) for i, group in enumerate(groups)},
            "both_wordings": int(values[:, mask].all(axis=0).sum()),
        }
        for name, mask in subsets.items()
    }


def pair(plan, role, values, groups, subsets, packets_by_role):
    reference = plan["same_topology_references"][role]
    delta = values[role] - values[reference]
    subsets_report = {}
    for name, mask in subsets.items():
        selected = delta[:, mask]
        effects = 100 * selected.mean(axis=0)
        idx = np.random.default_rng(plan["seed"]).integers(len(effects), size=(plan["draws"], len(effects)))
        subsets_report[name] = {
            "delta_pp": float(effects.mean()),
            "ci95_pp": np.quantile(effects[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            "gains_losses_by_wording": [[int((d > 0).sum()), int((d < 0).sum())] for d in selected],
        }
    paper = panel.READ(panel.WORK / f"comparison_{role}.json")
    evidence = packets_by_role[role] | packets_by_role[reference]
    if (
        paper["reference"] != reference
        or paper["candidate"] != role
        or paper["protocol_sha256"] != sha(panel.LOCK)
        or paper["packets"] != evidence
        or paper["wording_order"] != list(groups)
        or paper["ci95_pp"] != subsets_report["all"]["ci95_pp"]
    ):
        raise ValueError("Aggregate did not reproduce the frozen panel comparison")
    for name, mask in subsets.items():
        record = paper["counts"][name]
        item = subsets_report[name]
        gains, losses = np.array(item["gains_losses_by_wording"]).sum(axis=0)
        if (
            record["candidate"] != values[role][:, mask].sum(axis=1).tolist()
            or record["reference"] != values[reference][:, mask].sum(axis=1).tolist()
            or record["delta_pp"] != item["delta_pp"]
            or (record["gains"], record["losses"]) != (gains, losses)
        ):
            raise ValueError("The original matched comparator and aggregate diagnostics disagree")
    return {
        "reference": reference,
        "subsets": subsets_report,
        "passes_noninferiority": paper["passes_noninferiority"],
    }


def publish(stage):
    plan = panel.freeze()
    native = panel.native
    bank = panel.READ(panel.ROWS)
    groups = native.GROUPS
    ids = [row["id"] for row in bank[groups[0]]]
    if len(ids) != 36 or any([row["id"] for row in bank[group]] != ids for group in groups):
        raise ValueError("Frozen evaluation requires all underlying IDs in the same order")
    subsets = {"all": np.ones(len(ids), dtype=bool)} | {
        name: np.array([row["family"] in data["families"] for row in bank[groups[0]]])
        for name, data in plan["strata"].items()
    }
    added = CANDIDATES if stage == "matched" else ()
    values, all_packets = {}, {}
    with patch.multiple(native, REPORT=panel.REPORT, WORK=panel.WORK, LOCK=panel.LOCK, ROWS=panel.ROWS):
        for role in (*BASELINES, *added):
            values[role], all_packets[role] = panel.gather(plan, role, ids)
    output = {
        "protocol_sha256": sha(panel.LOCK),
        "n_tasks": len(ids),
        "wording_order": list(groups),
        "comparisons": {
            role: pair(plan, role, values, groups, subsets, all_packets)
            for role in (panel.PROJECTED_KEY, *added)
        },
        "counts": {role: counts(value, groups, subsets) for role, value in values.items()},
        "packets": {path: digest for role in all_packets.values() for path, digest in role.items()},
    }
    if added:
        output["physical_registrations"] = {role: sha(panel.REPORT / role / "model.json") for role in added}
    filename = panel.REPORT / f"{stage}_aggregate.json"
    if filename.exists():
        if panel.READ(filename) != output:
            raise ValueError("Prepared aggregate disagrees with the published matched evidence")
    else:
        write_json(filename, output)
    print(filename, sha(filename), output["counts"], output["comparisons"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline", "matched"))
    publish(parser.parse_args().stage)
