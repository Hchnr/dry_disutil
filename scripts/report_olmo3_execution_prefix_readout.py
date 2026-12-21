"""Verify and pair the frozen same-device execution-prefix readout runs."""

import argparse

import numpy as np

from scripts import eval_olmo3_execution_prefix_readout as evaluate
from scripts import olmo3_execution_prefix_readout as repair
from scripts.ifeval_run import sha, verify, write_json


DOMAINS = ("dev_code", "fixed_code_36", "dev_math")


def main(domains):
    plan = evaluate.freeze()
    rng = np.random.default_rng(plan["seed"])
    comparison = {}
    for domain in domains:
        ids = [q["id"] for q in evaluate.cases_for(plan, domain)]
        names = evaluate.ARMS[:2] if domain == "dev_math" else evaluate.ARMS
        scores, receipts = {}, {}
        for role in names:
            raw, stamp = evaluate.paths(role, domain)
            receipt = evaluate.READ(stamp)
            verify(evaluate.LOCK, receipt["protocol_sha256"])
            verify(raw, receipt["raw_sha256"])
            rows = evaluate.READ(raw)
            verify(evaluate.LOCK, rows["protocol_sha256"])
            if [r["id"] for r in rows["rows"]] != ids:
                raise ValueError("Actual generation differs from the registered IDs or order")
            scores[role] = {r["id"]: r for r in rows["rows"]}
            receipts[role] = receipt
        if len({receipt["gpu"] for receipt in receipts.values()}) != 1:
            raise ValueError("Comparison crossed physical devices")
        subsets = {"all": ids}
        if domain == "dev_code":
            excluded = repair.freeze()["wins"]
            subsets["outside_fitted_program"] = [i for i in ids if i not in excluded]
        pairs = {}
        for subset, valid in subsets.items():
            draws = rng.integers(len(valid), size=(plan["matched_item_draws"], len(valid)))
            stats = {}
            for index, a in enumerate(names[1:], 1):
                for b in names[:index]:
                    delta = np.array([int(scores[a][i]["strict"])-int(scores[b][i]["strict"]) for i in valid])
                    same = sum((scores[a][i]["tokens"], scores[a][i]["finish"]) ==
                               (scores[b][i]["tokens"], scores[b][i]["finish"]) for i in valid)
                    stats[f"{a}_vs_{b}"] = {
                        "n": len(valid), "strict": [sum(scores[role][i]["strict"] for i in valid) for role in (a, b)],
                        "delta_pp": float(delta.mean()*100), "exact_trajectories": same,
                        "ci95_pp": (np.quantile(delta[draws].mean(1), [.025, .975])*100).tolist(),
                        "wins": [i for i, d in zip(valid, delta, strict=True) if d > 0],
                        "losses": [i for i, d in zip(valid, delta, strict=True) if d < 0],
                    }
            pairs[subset] = stats
        comparison[domain] = {"receipts": receipts, "pairs": pairs}
    output = evaluate.REPORT / ("paired_execution.json" if set(domains) == set(DOMAINS) else
                                f"paired_{'_'.join(domains)}.json")
    write_json(output, {"protocol_sha256": sha(evaluate.LOCK), "domains": comparison})
    print({k: {x: q["counts"] for x, q in v["receipts"].items()} for k, v in comparison.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--domains", choices=DOMAINS, nargs="+", default=DOMAINS)
    main(cli.parse_args().domains)
