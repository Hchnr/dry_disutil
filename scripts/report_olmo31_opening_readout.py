"""Pair complete-format and signature results at the underlying problem level."""

import argparse
from pathlib import Path

import numpy as np

from scripts import eval_olmo31_opening_readout as evaluation
from scripts.ifeval_run import sha, verify, write_json


def summarize(p, panel):
    rows = evaluation.prompts(panel)
    ledger, evidence, cases_by_group = {}, {}, {}
    ordered = evaluation.ROLES
    for group, cases in rows.items():
        field = "strict" if group.startswith("math") else "correct"
        ledger[group], cases_by_group[group] = {}, {}
        for role in ordered:
            is_reused = panel == "official" and role in ("math31", "code31")
            archive = evaluation.archive
            folder = archive.REPORT / role if is_reused else evaluation.REPORT / panel / role
            lock = archive.LOCK if is_reused else evaluation.LOCK
            results = {}
            for i in range(0, len(cases), p["batch"]):
                path = folder / f"{group}_{i:02d}.json"
                r = evaluation.READ(path)
                verify(lock, r["protocol_sha256"])
                raw = Path(r["raw"])
                verify(raw, r["sha256"])
                if r["model"] != p["models"][role]:
                    raise ValueError("Off-protocol model in confirmation")
                results.update((q["id"], q) for q in evaluation.READ(raw))
                evidence[str(path)] = sha(path)
            if set(results) != {q["id"] for q in cases}:
                raise ValueError("The paired case set changed")
            cases_by_group[group][role] = {
                qid: {"passed": bool(q[field]), "strict": bool(q["strict"]),
                      "target_first": q["tokens"][:1] == [p["opening"]], "finish": q["finish"]}
                for qid, q in results.items()
            }
            ledger[group][role] = {"n": len(results)}
            for flag in ("passed", "strict", "target_first"):
                ledger[group][role][flag] = sum(v[flag] for v in cases_by_group[group][role].values())
    specs = [("code_completion", "code_closed")]
    if panel == "official":
        specs.append(("math_canonical", "math_reordered"))
    point, boot = dict.fromkeys(ordered, 0.), dict.fromkeys(ordered, 0.)
    rng = np.random.default_rng(118149)
    for a, b in specs:
        ids = [q["id"] for q in rows[a]]
        if ids != [q["id"] for q in rows[b]]:
            raise ValueError("The paired formats disagree on question order")
        draw = rng.integers(0, len(ids), (30000, len(ids)))
        for role in ordered:
            v = np.array([.5*(cases_by_group[a][role][i]["passed"] + cases_by_group[b][role][i]["passed"])
                          for i in ids])
            point[role] += 100 / len(specs) * float(v.mean())
            boot[role] += 100 / len(specs) * v[draw].mean(1)
    strongest = max(point["math31"], point["code31"])
    top = np.maximum(boot["math31"], boot["code31"])
    paired = {}
    for label, m, d in (("strongest_teacher", strongest, top), ("code31", point["code31"], boot["code31"]),
                        ("reverse", point["reverse"], boot["reverse"])):
        paired[label] = {"difference": point["writeback"]-m,
                         "ci": np.quantile(boot["writeback"]-d, (.025, .975)).tolist()}
    result = {"protocol_sha256": sha(evaluation.LOCK), "evidence": evidence, "groups": ledger,
              "macro": point, "paired": paired, "cases": cases_by_group}
    write_json(evaluation.REPORT / f"{panel}_summary.json", result)
    print(panel, ledger, point, paired, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", choices=("authored", "official"))
    args = ap.parse_args()
    summarize(evaluation.freeze(), args.panel)
