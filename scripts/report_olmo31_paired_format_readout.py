"""Score complete held-out runs and resample paired underlying question groups."""

import argparse
from pathlib import Path

import numpy as np

from scripts import eval_olmo31_opening_readout as precursor
from scripts import eval_olmo31_paired_format_readout as experiment
from scripts.ifeval_run import sha, verify, write_json


def location(panel, role):
    if panel == "official":
        if role in ("code31", "math31"):
            return experiment.native.REPORT / role, experiment.native.LOCK
        if role == "single_code":
            return precursor.REPORT / panel / "writeback", precursor.LOCK
    return experiment.REPORT / panel / role, experiment.LOCK


def collect(plan, panel, roles):
    sets = experiment.prompts(panel)
    data, tables, evidence = {}, {}, {}
    for group, rows in sets.items():
        field = "strict" if group.startswith("math") else "correct"
        data[group], tables[group] = {}, {}
        for role in roles:
            expected = experiment.spec_for(plan, role)
            root, lock = location(panel, role)
            observed = {}
            for i in range(0, len(rows), plan["batch"]):
                path = root / f"{group}_{i:02d}.json"
                meta = experiment.READ(path)
                verify(lock, meta["protocol_sha256"])
                raw = Path(meta["raw"])
                verify(raw, meta["sha256"])
                if meta["model"] != expected:
                    raise ValueError("Unexpected checkpoint in native packets")
                observed.update((r["id"], r) for r in experiment.READ(raw))
                evidence[str(path)] = sha(path)
            if set(observed) != {q["id"] for q in rows}:
                raise ValueError("Off-protocol result inventory")
            data[group][role] = {i: {"passed": bool(r[field]), "strict": bool(r["strict"]),
                                    "opening": r["tokens"][:1] == [plan["target"]]} for i, r in observed.items()}
            tables[group][role] = {"n": len(observed)} | {
                m: sum(v[m] for v in data[group][role].values()) for m in ("passed", "strict", "opening")
            }
    return sets, data, tables, evidence


def aggregate(sets, data, roles, panel):
    domains = {"math": [g for g in sets if g.startswith("math")],
               "code": [g for g in sets if g.startswith("code")]}
    rng = np.random.default_rng(984321)
    score = {"macro": dict.fromkeys(roles, 0.)}
    draws = dict.fromkeys(roles, 0.)
    for domain, formats in domains.items():
        items = sets[formats[0]]
        ids = [q["id"] for q in items]
        families = list(dict.fromkeys(q["family"] if panel == "new" else q["id"] for q in items))
        if any(ids != [q["id"] for q in sets[g]] for g in formats[1:]):
            raise ValueError("The subject's prompt formats are not paired")
        partition = {k: [q["id"] for q in items if (q["family"] if panel == "new" else q["id"]) == k]
                     for k in families}
        index = rng.integers(0, len(families), (30000, len(families)))
        score[domain] = {}
        for role in roles:
            group = np.array([np.mean([data[g][role][qid]["passed"] for g in formats for qid in partition[k]])
                              for k in families])
            score[domain][role] = 100*float(group.mean())
            score["macro"][role] += score[domain][role]/2
            draws[role] += 50*group[index].mean(1)
    teachers = ("math31", "code31")
    best = max(score["macro"][r] for r in teachers)
    stronger = np.maximum(draws["math31"], draws["code31"])
    out = {}
    for role in roles:
        comparators = {"strongest_teacher": (best, stronger)}
        if role.startswith("fusion_") and role != "fusion_parent" and "fusion_parent" in roles:
            comparators["anchor"] = (score["macro"]["fusion_parent"], draws["fusion_parent"])
        if role.startswith("code_"):
            comparators["anchor"] = (score["macro"]["code31"], draws["code31"])
        out[role] = {k: {"difference": score["macro"][role]-m,
                         "ci": np.quantile(draws[role]-dist, (.025, .975)).tolist()}
                     for k, (m, dist) in comparators.items()}
    return score, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("new", "official"))
    parser.add_argument("--roles", nargs="+", choices=(*experiment.BASELINES, *experiment.DYNAMIC), required=True)
    args = parser.parse_args()
    if not {"code31", "math31"} <= set(args.roles):
        raise ValueError("Both intact teachers are required in a comparison")
    plan = experiment.freeze()
    sets, results, tables, evidence = collect(plan, args.panel, args.roles)
    scores, paired = aggregate(sets, results, args.roles, args.panel)
    write_json(experiment.REPORT / f"{args.panel}_summary.json", {
        "protocol_sha256": sha(experiment.LOCK), "evidence": evidence, "roles": args.roles,
        "groups": tables, "scores": scores, "paired": paired, "outcomes": results,
    })
    print(args.panel, tables, scores, paired, flush=True)
