"""Summarize the exploratory soft-penalty artifact on the frozen paired cases."""

import numpy as np

from scripts import eval_olmo3_layout_regularized_readout as soft
from scripts import eval_olmo3_shape_projected_readout as native
from scripts import olmo3_layout_regularized_readout as fit
from scripts.ifeval_run import sha, write_json


def summarize():
    plan = soft.freeze()
    roles = (*native.PRIMARY_ROLES, fit.ROLE)
    seed = np.random.default_rng(plan["bootstrap_seed"])
    cases = native.exp.READ(native.CASES)
    draws = {
        domain: seed.integers(0, len(rows), (plan["bootstrap_draws"], len(rows)))
        for domain, rows in cases.items()
    }
    results = {view: {"domains": {}, "paired": {}} for view in ("4", "8", "both")}
    scores = {view: {} for view in results}

    for domain, rows in cases.items():
        ids = [row["id"] for row in rows]
        for role in roles:
            strict = {}
            for batch in (4, 8):
                recorded = native.load(role, batch, domain)
                if set(recorded) != set(ids):
                    raise ValueError(f"{role} B{batch} does not cover all frozen {domain} cases")
                strict[str(batch)] = np.array([recorded[k]["strict"] for k in ids], dtype=bool)
            strict["both"] = strict["4"] & strict["8"]
            for view, flags in strict.items():
                counts = results[view]["domains"].setdefault(domain, {})
                counts[role] = {"strict": int(flags.sum()), "n": len(ids)}
                if view == "both":
                    counts[role]["different_result_between_batches"] = int(
                        (strict["4"] != strict["8"]).sum()
                    )
                scores[view][role] = scores[view].get(role, 0.) + flags[draws[domain]].mean(1) / len(cases)

    for view, result in results.items():
        macro = {}
        for role in roles:
            rates = [
                domain[role]["strict"] / domain[role]["n"]
                for domain in result["domains"].values()
            ]
            macro[role] = float(np.mean(rates) * 100)
        result["macro_pct"] = macro
        for control in native.PRIMARY_ROLES:
            delta = (scores[view][fit.ROLE] - scores[view][control]) * 100
            result["paired"][f"{fit.ROLE}_vs_{control}"] = {
                "macro_pp": macro[fit.ROLE] - macro[control],
                "ci95_pp": np.quantile(delta, [.025, .975]).tolist(),
            }
    write_json(
        fit.REPORT / "cold_paired_results.json",
        {"protocol_sha256": sha(soft.LOCK), "results": results},
    )


if __name__ == "__main__":
    summarize()
