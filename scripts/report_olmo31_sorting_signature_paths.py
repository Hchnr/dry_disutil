"""Pair independent signature program scores and standard regressions."""

import numpy as np

from scripts import eval_olmo31_sorting_signature_paths as sweep
from scripts.ifeval_run import sha, write_json


suite, study, candidate = sweep.suite, sweep.study, sweep.candidate


def summarize():
    protocol = sweep.held_protocol()
    cases = study.READ(suite.WORK / "held.json")
    expected = [q["id"] for q in cases]
    families = sorted({q["family"] for q in cases})
    counts, clusters, outcomes, refs = {}, {}, {}, [sweep.LOCK]
    for role in protocol["roles"]:
        file = suite.REPORT / f"path_{role}_held.json"
        rows = study.leases.pinned(file)["rows"]
        refs.append(file)
        if any([r["id"] for r in rows[b]] != expected for b in ("1", "4")):
            raise ValueError("Paired evaluation case order changed")
        same = [a["strict"] and b["strict"] for a, b in zip(rows["1"], rows["4"], strict=True)]
        tagged = list(zip(cases, same, strict=True))
        outcomes[role] = (same, rows)
        counts[role] = {m: sum(p for q, p in tagged if q["mode"] == m) for m in ("index", "visit")}
        clusters[role] = np.array([np.mean([p for q, p in tagged if q["family"] == f]) for f in families])
    rng = np.random.default_rng(protocol["seed"])
    draws = rng.integers(len(families), size=(protocol["bootstrap_draws"], len(families)))
    chosen = clusters[candidate.ROLE]
    delta = {}
    for other in ("fixed_masked", "paired_column", "context_balanced_rows", "best_teacher"):
        baseline = [clusters[m] for m in ("code31", "math31")] if other == "best_teacher" else [clusters[other]]
        d = chosen[draws].mean(1) - np.maximum.reduce([z[draws].mean(1) for z in baseline])
        delta[other] = {"point_pp": float(100 * (chosen.mean() - max(x.mean() for x in baseline))),
                        "ci95_pp": (100 * np.quantile(d, [.025, .975])).tolist()}
    auxiliary = {}
    for task in ("human", "canary"):
        file = suite.REPORT / f"path_{candidate.ROLE}_{task}.json"
        base = (study.REPORT / "fixed_masked_humaneval_guard.json" if task == "human" else
                sweep.previous.REPORT / "fixed_masked_canary.json")
        new_rows = study.leases.pinned(file)["rows"]["whole"]
        old_rows = study.leases.pinned(base)["rows"]
        refs.extend((file, base))
        if task == "human":
            stops = set(study.freeze()["stops"])
            old_rows = [r | {"natural_eos": r["eos"]} for r in old_rows]
            new_rows = [r | {"tokens": r["tokens"][:-1] if r["tokens"] and r["tokens"][-1] in stops else r["tokens"]}
                        for r in new_rows]
        exact = sweep.compare_exact(new_rows, old_rows)
        effect = np.asarray([int(a["correct"]) - int(b["correct"]) for a, b in zip(new_rows, old_rows, strict=True)])
        resamples = rng.integers(len(effect), size=(protocol["bootstrap_draws"], len(effect)))
        auxiliary[task] = {"n": len(new_rows), "exact": sum(exact.values()),
                           "correct": sum(r["correct"] for r in new_rows), "strict": sum(r["strict"] for r in new_rows),
                           "base_correct": sum(r["correct"] for r in old_rows),
                           "ci95_pp": (100 * np.quantile(effect[resamples].mean(1), [.025, .975])).tolist(),
                           "gains": [a["id"] for a, b in zip(new_rows, old_rows, strict=True) if a["correct"] and not b["correct"]],
                           "losses": [a["id"] for a, b in zip(new_rows, old_rows, strict=True) if b["correct"] and not a["correct"]]}
    main, target = outcomes[candidate.ROLE]
    base, anchor = outcomes["fixed_masked"]
    matched = {label: [] for label in ("gain", "loss")}
    for i, (a, b) in enumerate(zip(main, base, strict=True)):
        if a == b:
            continue
        first = {}
        for batch in ("1", "4"):
            prior, after = anchor[batch][i]["tokens"], target[batch][i]["tokens"]
            step = next((j for j, (old, new) in enumerate(zip(prior, after)) if old != new), None)
            first[batch] = ({"step": step, "old": prior[step], "new": after[step]} if step is not None else None)
        matched["gain" if a else "loss"].append({"id": expected[i], "first": first})
    report = {"pins": {str(p): sha(p) for p in refs}, "strict_both": counts, "paired": delta,
              "changes_from_fixed": matched, **auxiliary}
    write_json(suite.REPORT / "path_held_summary.json", report)
    print(counts, delta, auxiliary, flush=True)


if __name__ == "__main__":
    summarize()
