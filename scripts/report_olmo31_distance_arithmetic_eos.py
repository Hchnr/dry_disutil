"""Report natural termination separately from strict arithmetic on the frozen bank."""

import argparse
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_distance_arithmetic_holdout as panel
from scripts.ifeval_run import sha

NATIVE = panel.native


def load_role(plan, role, ids):
    _, model_sha = NATIVE.model_for(plan, role)
    views, evidence = [], {}
    for group in NATIVE.GROUPS:
        scores = {}
        for start in range(0, len(ids), plan["batch"]):
            selected = ids[start : start + plan["batch"]]
            for row in NATIVE.read_result(role, group, start, model_sha, selected):
                natural = row["finish"] == "eos"
                if row["strict"] != (row["correct"] and natural):
                    raise ValueError(
                        "Strict result differs from the original native exact-answer plus EOS scorer"
                    )
                scores[row["id"]] = (natural, row["correct"])
            proof, _ = NATIVE.packet_paths(role, group, start)
            evidence[str(proof)] = sha(proof)
        views.append([scores[key] for key in ids])
    return np.array(views, dtype=int), evidence


def summarize(with_output):
    plan = panel.freeze()
    bank = panel.READ(panel.ROWS)
    ids = [row["id"] for row in bank[NATIVE.GROUPS[0]]]
    if len(ids) != plan["n_underlying_tasks"] or any(
        [row["id"] for row in bank[g]] != ids for g in NATIVE.GROUPS
    ):
        raise ValueError("Both distance conditions must retain the same fixed task population")
    roles = (*panel.REFERENCES, panel.OUTPUT) if with_output else panel.REFERENCES
    rows, packets = {}, {}
    with patch.multiple(NATIVE, REPORT=panel.REPORT, WORK=panel.WORK, LOCK=panel.LOCK, ROWS=panel.ROWS):
        for role in roles:
            rows[role], proof = load_role(plan, role, ids)
            packets.update(proof)
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    scores, pairs = {}, {}
    for role, r in rows.items():
        scores[role] = {}
        for n, group in enumerate(NATIVE.GROUPS):
            t = r[n]
            distance = panel.VIEWS[group]
            eos, correct = t[:, 0], t[:, 1]
            scores[role][distance] = {
                "natural_eos": int(eos.sum()),
                "correct_integer": int(correct.sum()),
                "natural_eos_but_incorrect": int((eos & (1 - correct)).sum()),
                "correct_without_natural_eos": int((correct & (1 - eos)).sum()),
            }
    for left, right in panel.COMPARISONS:
        if not {left, right} <= rows.keys():
            continue
        difference = rows[left][:, :, 0] - rows[right][:, :, 0]
        marginal = 100 * difference.mean(axis=0)
        interaction = 100 * (difference[1] - difference[0])
        if not np.isclose(interaction.mean(), 100 * (difference[1].mean() - difference[0].mean())):
            raise ValueError("The paired EOS interaction does not equal the observed distance difference")
        pairs[f"{left}_vs_{right}"] = {
            "eos_delta_pp": float(marginal.mean()),
            "eos_ci95_pp": np.quantile(marginal[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            "eos_delta_pp_by_distance": {
                panel.VIEWS[g]: float(100 * difference[i].mean()) for i, g in enumerate(NATIVE.GROUPS)
            },
            "eos_far_minus_near_effect_pp": float(interaction.mean()),
            "eos_far_minus_near_effect_ci95_pp": np.quantile(
                interaction[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    result = {
        "protocol_sha256": sha(panel.LOCK),
        "strict_primary_rule_unchanged": True,
        "n_underlying_tasks": len(ids),
        "n_deliveries_per_model": 2 * len(ids),
        "eos_diagnostics": scores,
        "paired_eos": pairs,
        "packets": packets,
    }
    path = panel.REPORT / ("natural_eos_with_output.json" if with_output else "natural_eos.json")
    panel.qk.factorial.write_once(path, result)
    print(path, sha(path), scores, pairs, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-output", action="store_true")
    summarize(parser.parse_args().with_output)
