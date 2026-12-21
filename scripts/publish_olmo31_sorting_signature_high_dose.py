"""Assess the separately named higher-dose arm without reopening the low-dose result."""

import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open

from scripts import expand_olmo31_sorting_signature_competitors as expanded
from scripts.ifeval_run import sha, verify, write_json


narrow, balanced, study, suite = expanded.narrow, expanded.balanced, expanded.study, expanded.suite
LOCK = suite.REPORT / "higher_dose_protocol.json"
PROOF = suite.REPORT / "higher_dose_candidate.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    failed = study.leases.pinned(expanded.PROOF)
    if failed["passed"]:
        raise ValueError("This arm diagnoses the original dose limit")
    source = study.leases.pinned(expanded.LOCK)
    refs = (Path(__file__), suite.LOCK, expanded.LOCK, expanded.PROOF)
    rules = source | {"pins": {str(p): sha(p) for p in refs}, "max_relative_l2": .08,
                      "scope": "Exploratory higher-dose arm fixed after the source-only low-dose failure. "
                               "Same loss, support, constraints, data, physical parameter count, and "
                               "independent test. Permit eight percent of the original sort row norm."}
    write_json(LOCK, rules)
    return rules


def build(gpu):
    if PROOF.exists():
        return study.leases.pinned(PROOF)
    plan, lock = study.freeze(), freeze()
    _, known, source_refs, _ = balanced.source_winners(plan)
    (state, marks, desired, positive), trace_refs = narrow.observed_rows(lock)
    order = np.concatenate((np.flatnonzero(positive), np.flatnonzero(~positive)))
    states = np.vstack((np.stack([item[0] for item in known]), state[order]))
    marks, desired = marks[order], np.concatenate(([item[1] for item in known], desired[order]))
    ids, sort = lock["editable"], suite.freeze()["token"]
    spec = plan["models"]["fixed_masked"]
    path = Path(spec["path"]) / "model.safetensors"
    verify(path, spec["weights_sha256"])
    with safe_open(path, framework="pt", device="cpu") as weights:
        head = weights.get_tensor(narrow.ROW)
        original = head[ids].double().numpy()
    own, other = balanced.native_head(states, head, ids, gpu)
    first = len(known)
    own[first:, ids.index(sort)] = marks[:, 2]
    for col, token in enumerate(ids):
        present = marks[:, 1] == token
        own[first:, col][present] = marks[present, 3]
    unaffected = ~np.isin(marks[:, 0], ids)
    other[first:][unaffected] = marks[unaffected, 3]
    source_end = first + int(positive.sum())
    system = balanced.inequalities(states, desired, own, other, ids, source_end, lock)
    fitted, check = balanced.solve(states, original, system, source_end, sort, ids, lock)
    old = study.leases.pinned(expanded.PROOF)["audit"]["rounds"][-1]
    now = check["rounds"][-1]
    if any(old[key] != now[key] for key in ("active", "relative_l2", "min_margin")):
        raise ValueError("The higher-dose protocol must replay the same numeric solution")
    data = {"pins": {str(p): sha(p) for p in (LOCK, *trace_refs, *source_refs)}, "passed": check["passed"],
            "audit": check, "editable": ids, "source_positions": source_end, "all_positions": len(states)}
    if check["passed"]:
        data["model"] = narrow.export(spec, ids, fitted)
        data["changes"] = np.count_nonzero(fitted != original, axis=1).tolist()
    write_json(PROOF, data)
    print("higher-dose exact replay", now, data.get("model"), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    build(args.gpu)
