"""Compare the projected and ordinary directions at matched support and movement."""

import argparse
from statistics import median

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import math_revision_additive_transport as transport
from scripts import math_revision_matched_group as matched
from scripts import math_revision_trajectory_fold as fit
from scripts import math_revision_trajectory_protocol as protocol
from scripts.audit_math_code_channel_formal import common_prefix
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

OUTPUT = protocol.FOLDER / "matched_controls_scores.json"


def paired_trajectory_changes(anchor, other, ids):
    split = []
    for key in ids:
        a, b = anchor[key], other[key]
        if a["generated"] != b["generated"] or a["finish"] != b["finish"]:
            split.append(common_prefix(a["generated"], b["generated"]))
    return {"exact_trajectory_and_finish": len(ids) - len(split),
            "median_first_different_token_among_changed": median(split) if split else None}


def compare(stage, plan, include_transport=False):
    roles = ("code", *fit.ROLES, "matched-direct-code31", matched.ROLE)
    if include_transport:
        roles += (transport.ROLE,)
    runs = [protocol.checked(stage, role) for role in roles]
    ids = {r["row"]["id"] for r in plan["cohorts"][stage]}
    records = [{r["id"]: r for r in run["rows"]} for run in runs]
    if any(len(run["rows"]) != len(ids) or set(rows) != ids for run, rows in zip(runs, records, strict=True)):
        raise ValueError("Different prediction IDs in matched-control assessment")
    math = sorted(i for i in ids if records[0][i]["task"] == "gsm_diag")
    code = sorted(ids - set(math))
    arrays = {"math_raw": np.asarray([[r[i]["correct"] for i in math] for r in records], dtype=float),
              "math_completed": np.asarray([[r[i]["correct"] and r[i]["finish"] != "length" for i in math]
                                            for r in records], dtype=float),
              "mbpp": np.asarray([[r[i]["correct"] for i in code] for r in records], dtype=float)}
    output = {"counts": {k: dict(zip(roles, map(int, v.sum(1)), strict=True)) for k, v in arrays.items()},
              "denominators": [len(math), len(code)], "contrasts": {},
              "row_sha256": {r: sha(protocol.WORK / f"{stage}_{r}.json") for r in roles}}
    output["raw_trajectory_vs_code"] = {
        role: {"math": paired_trajectory_changes(records[0], rows, math),
               "program": paired_trajectory_changes(records[0], rows, code)}
        for role, rows in zip(roles[1:], records[1:], strict=True)}
    for metric in ("math_raw", "math_completed"):
        point, draws = bootstrap({metric: arrays[metric], "mbpp": arrays["mbpp"]}, 10_000, 20261219)
        output["contrasts"][metric] = {control: {task: paired(p[1]-p[j], draws[task][1]-draws[task][j])
                                        for task, p in point.items()}
                                        for j, control in ((0, "code"), (4, matched.ROLE))}
        if include_transport:
            output["contrasts"][metric]["additive_vs_code"] = {
                task: paired(p[-1]-p[0], draws[task][-1]-draws[task][0]) for task, p in point.items()}
    return output


def main(include_transport=False):
    plan = protocol.freeze()
    geometry = read_json(matched.GEOMETRY)
    verify(matched.LOCK, geometry["plan_sha256"])
    if not geometry["has_candidate"]:
        raise ValueError("No physically matched exact-midpoint control")
    result = {"protocol_sha256": sha(protocol.LOCK), "geometry_sha256": sha(matched.GEOMETRY),
              "stage": {s: compare(s, plan, include_transport) for s in ("development", "reserve")}}
    path = OUTPUT
    if include_transport:
        manifest = protocol.receipt(transport.ROLE)
        verify(transport.LOCK, read_json(manifest)["transport_lock_sha256"])
        result["transport_lock_sha256"] = sha(transport.LOCK)
        result["transport_manifest_sha256"] = sha(manifest)
        path = protocol.FOLDER / "additive_transport_scores.json"
    write_json(path, result)
    for stage, data in result["stage"].items():
        print(stage, data["counts"], data["contrasts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-transport", action="store_true")
    main(parser.parse_args().with_transport)
