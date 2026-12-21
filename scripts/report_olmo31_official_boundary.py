"""Pair fixed public math, signature completion and both complete-code formats."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_clause_official_boundary as study
from scripts.ifeval_run import sha, verify, write_json

READ = study.READ
MATH = ("math_canonical", "math_reordered")
ARCHIVED = (*MATH, "code_completion")
TEACHERS = ("math31", "code31")
CANDIDATE = "fusion_unrestricted"


def archived(group, role, spec):
    cases = study.EVAL.prompts(study.PANEL)[group]
    receipts = []
    values = {}
    criterion = "strict" if group in MATH else "correct"
    if role in TEACHERS:
        folder, protocol = study.EVAL.native.REPORT / role, study.EVAL.native.LOCK
    else:
        folder, protocol = study.EVAL.REPORT / study.PANEL / role, study.EVAL.LOCK
    for loc in sorted(folder.glob(f"{group}_*.json")):
        q = READ(loc)
        verify(protocol, q["protocol_sha256"])
        verify(q["raw"], q["sha256"])
        if q["model"] != spec:
            raise ValueError("An archived score differs in model identity")
        for row in READ(q["raw"]):
            if row["id"] in values:
                raise ValueError("Duplicate public question score")
            values[row["id"]] = bool(row[criterion])
        receipts.extend((loc, Path(q["raw"])))
    if set(values) != {q["id"] for q in cases}:
        raise ValueError("Missing official math or signature cases")
    return values, receipts


def pair(rec, names):
    ids = sorted(rec[names[0]])
    if not all(set(rec[k]) == set(ids) for k in names):
        raise ValueError("The underlying question sets differ by wording")
    return np.array([[rec[k][qid] for k in names] for qid in ids], dtype=float).mean(axis=1)


def main():
    _, plan = study.freeze()
    cases = READ(study.ROWS)[study.PANEL]
    groups = {}
    evidence = []
    for role, spec in plan["models"].items():
        out = {}
        for group in ARCHIVED:
            out[group], files = archived(group, role, spec)
            evidence.extend(files)
        for arm in study.NEW:
            path = study.REPORT / f"{role}_{study.PANEL}_{arm}.json"
            q = READ(path)
            verify(study.LOCK, q["protocol_sha256"])
            verify(q["raw"], q["raw_sha256"])
            if q["checkpoint"] != spec["shards"]:
                raise ValueError("Public output checkpoint does not match the analysis")
            actual = READ(q["raw"])
            if len(actual) != len(cases[arm]) or {r["id"] for r in actual} != {r["id"] for r in cases[arm]}:
                raise ValueError("Incomplete program results")
            out[arm] = {r["id"]: bool(r["correct"]) for r in actual}
            out[arm+"_eos"] = {r["id"]: bool(r["strict"]) for r in actual}
            evidence.extend((path, Path(q["raw"])))
        groups[role] = out

    rng = np.random.default_rng(plan["seed"])
    math_size = len(groups[CANDIDATE][MATH[0]])
    code_size = len(cases[study.NEW[0]])
    rm = rng.integers(math_size, size=(plan["draws"], math_size))
    rc = rng.integers(code_size, size=(plan["draws"], code_size))
    scores = {}
    for label, formats in (("execute", study.NEW),
                           ("full_program_eos", tuple(k+"_eos" for k in study.NEW))):
        point, repeats = {}, {}
        for role, rec in groups.items():
            m, c = pair(rec, MATH), pair(rec, ("code_completion", *formats))
            point[role] = {"math": float(m.mean())*100, "code": float(c.mean())*100,
                           "macro": float((m.mean()+c.mean())*50)}
            repeats[role] = (m[rm].mean(axis=1)+c[rc].mean(axis=1))*50
        delta = repeats[CANDIDATE] - np.maximum(repeats[TEACHERS[0]], repeats[TEACHERS[1]])
        chosen = point[CANDIDATE]["macro"] - max(point[r]["macro"] for r in TEACHERS)
        scores[label] = {"per_role": point, "diff_strongest_teacher": chosen,
                         "ci_strongest_teacher": np.quantile(delta, (.025, .975)).tolist()}
    counts = {r: {k: [sum(rows.values()), len(rows)] for k, rows in v.items()} for r, v in groups.items()}
    write_json(study.REPORT / "comparison.json", {"protocol_sha256": sha(study.LOCK),
                                                  "pins": {str(f): sha(f) for f in evidence},
                                                  "groups": counts, "per_case": groups, "scores": scores})
    print(counts, scores, flush=True)


if __name__ == "__main__":
    main()
