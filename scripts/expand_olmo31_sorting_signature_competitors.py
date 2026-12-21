"""Expand the editable rivals without changing the dose or path constraints."""

import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open

from scripts import compile_olmo31_sorting_signature_paths as narrow
from scripts.ifeval_run import sha, verify, write_json


suite, study, balanced = narrow.suite, narrow.study, narrow.balanced
LOCK = suite.REPORT / "expanded_competitor_protocol.json"
PROOF = suite.REPORT / "expanded_competitor_candidate.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    source = study.leases.pinned(narrow.LOCK)
    if study.leases.pinned(narrow.PROOF)["passed"]:
        raise ValueError("Expansion is a response to a source-budget failure")
    rivals = {token for records in source["paths"].values() for r in records for token in r["native_top"][:4]}
    lock = source | {"pins": {str(p): sha(p) for p in (Path(__file__), narrow.LOCK, narrow.PROOF)},
                     "editable": sorted(set(source["editable"]) | rivals), "near_rank": 4,
                     "scope": "Include the original top-four rivals at selected source decisions. "
                              "Retain every path constraint and the original four-percent cap."}
    write_json(LOCK, lock)
    return lock


def build(gpu):
    if PROOF.exists():
        return study.leases.pinned(PROOF)
    plan = study.freeze()
    lock = freeze()
    _, known, receipt_paths, _ = balanced.source_winners(plan)
    (hidden, marks, wanted, positives), traces = narrow.observed_rows(lock)
    order = np.concatenate((np.flatnonzero(positives), np.flatnonzero(~positives)))
    states = np.vstack((np.stack([item[0] for item in known]), hidden[order]))
    marks = marks[order]
    want = np.concatenate(([item[1] for item in known], wanted[order]))
    ids, target = lock["editable"], suite.freeze()["token"]
    spec = plan["models"]["fixed_masked"]
    path = Path(spec["path"]) / "model.safetensors"
    verify(path, spec["weights_sha256"])
    with safe_open(path, framework="pt", device="cpu") as source:
        head = source.get_tensor(narrow.ROW)
        original = head[ids].double().numpy()
    own, unedited = balanced.native_head(states, head, ids, gpu)
    first = len(known)
    own[first:, ids.index(target)] = marks[:, 2]
    for col, row in enumerate(ids):
        matched = marks[:, 1] == row
        own[first:, col][matched] = marks[matched, 3]
    native_winner_unchanged = ~np.isin(marks[:, 0], ids)
    unedited[first:][native_winner_unchanged] = marks[native_winner_unchanged, 3]
    n_sources = first + int(positives.sum())
    constraints = balanced.inequalities(states, want, own, unedited, ids, n_sources, lock)
    rows, audit = balanced.solve(states, original, constraints, n_sources, target, ids, lock)
    result = {"pins": {str(p): sha(p) for p in (LOCK, *receipt_paths, *traces)}, "passed": audit["passed"],
              "audit": audit, "editable": ids, "source_positions": n_sources, "all_positions": len(states)}
    print("Expanded rivals fit", audit, flush=True)
    if audit["passed"]:
        result["model"] = narrow.export(spec, ids, rows)
        result["changes"] = np.count_nonzero(rows != original, axis=1).tolist()
    write_json(PROOF, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    build(args.gpu)
