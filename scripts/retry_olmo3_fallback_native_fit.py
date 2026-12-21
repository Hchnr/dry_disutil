"""Retry the frozen native source fit without the original dual multiplier cap."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import fit_olmo3_fallback_memory as core
from scripts.ifeval_run import sha, write_json

study, prior = core.study, core.prior
LOCK, FIT = core.LOCK, core.FIT
SELECTION = study.receipt("physical_selection")
ROLES = ("all_sources", "teachers_only")
PROOFS = ("causal_source", "late_teacher_source", "operational_source")


def paths(qualifier):
    role = f"fallback_memory_compact_{qualifier}"
    return {"LOCK": study.receipt(f"physical_{qualifier}_protocol"),
            "FIT": study.receipt(f"physical_{qualifier}_fit"), "MODEL": study.receipt(role), "ROLE": role}


def retry(qualifier, gpu):
    files = paths(qualifier)
    if not files["LOCK"].exists():
        initial, failure = prior.pinned(LOCK), prior.pinned(FIT)
        if failure["published"]:
            raise ValueError("The original solver already issued a candidate")
        selected = {}
        for key, anchor in initial["anchors"].items():
            if qualifier == "teachers_only" and anchor["teacher"] == "none_operational":
                continue
            selected[key] = next(q for tag in PROOFS if (q := study.saved(tag)["qualified"].get(key)) and
                                 (q["teacher"], q["anchor"]) == (anchor["teacher"], anchor["anchor"]))
        pairs = [core.parent.fork(q) for q in selected.values()]
        ids = sorted({word for actions in pairs for pair in actions for word in pair})
        deps = (Path(__file__), LOCK, FIT, *(study.receipt(s) for s in PROOFS))
        rule = initial | {"pins": {str(p): sha(p) for p in deps}, "alpha_limit": .5, "dual_iterations": 4800,
                          "editable": ids, "anchors": {k: initial["anchors"][k] for k in selected},
                          "calibration": core.calibrate(selected),
                          "distinct_initial_actions": len({a[0] for a in pairs}),
                          "scope": "Repeat the actual BF16 native constrained fit with the same row radii and a higher "
                                   "dual multiplier ceiling. The teacher-only role excludes the operational donor by "
                                   "provenance. Use only source calibration. Choose by source coverage before any held run."}
        write_json(files["LOCK"], rule)
    with patch.multiple(core, **files):
        return core.fit(gpu)


def select():
    if SELECTION.exists():
        return prior.pinned(SELECTION)
    candidates = {r: prior.pinned(paths(r)["FIT"]) for r in ROLES}
    chosen = next((q for q in ROLES if candidates[q]["published"]), None)
    deps = tuple(paths(r)["FIT"] for r in ROLES)
    result = {"pins": {str(p): sha(p) for p in (Path(__file__), *deps)}, "qualifier": chosen,
              "scope": "Framed only by source coverage, with all verified sources preceding teacher-only. "
                       "None of the older prospective or new independently authored arms were examined."}
    write_json(SELECTION, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=(*ROLES, "select"))
    p.add_argument("--gpu", type=int, default=3)
    args = p.parse_args()
    if args.role == "select":
        print(select(), flush=True)
    else:
        report = retry(args.role, args.gpu)
        print({k: report.get(k) for k in ("published", "positions", "failure", "audit")}, flush=True)
