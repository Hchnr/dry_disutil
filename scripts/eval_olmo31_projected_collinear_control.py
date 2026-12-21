"""Score the fixed collinear compact control with original native protocols."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_projected_axes_matched as reference
from scripts import olmo31_projected_axes_collinear_control as control
from scripts.ifeval_run import sha, verify, write_json


READ = reference.READ
NATIVE = reference.native
ROLES = (control.ROLE, reference.ROLE, "program_body_compact", "role_readout_fit_compact")


def protocol(kind):
    module = reference.BENCHMARKS[kind]
    original = READ(module.LOCK)
    verify(module.ROWS, original["rows_sha256"])
    registry = control.REPORT / f"matched_{kind}"
    work = control.WORK / f"matched_{kind}"
    lock = registry / "protocol.json"
    plan = READ(lock)
    verify(control.LOCK, plan["control_protocol_sha256"])
    verify(control.RECEIPT, plan["control_receipt_sha256"])
    verify(module.LOCK, plan["pinned_parent_protocol_sha256"])
    if plan["models"][control.ROLE] != READ(control.RECEIPT)["models"][control.ROLE]:
        raise ValueError("Matched-dose control registry is not bound to the physical published checkpoint")
    for field in ("groups","batch","shape","stops","rows_sha256","seed","draws"):
        if plan[field] != original[field]:
            raise ValueError("Collinear control altered original prompt geometry, score or bootstrap parameters")
    return module,original,plan,registry,work,lock


def run(kind, group, gpu):
    module, _, plan, report, work, lock = protocol(kind)
    if group not in plan["groups"]:
        raise ValueError("Unknown frozen wording")
    if kind == "fourth":
        lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with lease.open("a") as handle, patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=module.ROWS):
            fcntl.flock(handle, fcntl.LOCK_EX)
            NATIVE.run(plan, control.ROLE, group, gpu)
    else:
        with patch.multiple(module, REPORT=report, WORK=work, LOCK=lock):
            module.run(plan, control.ROLE, group, gpu)


def compare(kind):
    module, original, plan, report, work, lock = protocol(kind)
    projected_report = control.projection.REPORT / f"matched_{kind}"
    projected_work = control.projection.WORK / f"matched_{kind}"
    projected_lock = projected_report / "protocol.json"
    projected = READ(projected_lock)
    verify(module.LOCK, projected["pinned_parent_protocol_sha256"])
    verify(control.projection.REPORT / control.projection.ROLE / "checkpoints.json", projected["pinned_physical_sha256"])
    if plan["models"][reference.ROLE] != projected["models"][reference.ROLE]:
        raise ValueError("Projected reference changed after control registration")
    groups = plan["groups"]
    registry = READ(module.ROWS)
    ids = [x["id"] for x in registry[groups[0]]]
    if any(ids != [q["id"] for q in registry[g]] for g in groups):
        raise ValueError("Wording task identities are no longer paired")
    by_role, values, packets = {}, {}, {}
    key = "strict" if kind == "fourth" else "joint"
    for role in ROLES:
        if role == control.ROLE:
            paths = plan,report,work,lock
        elif role == reference.ROLE:
            paths = projected,projected_report,projected_work,projected_lock
        else:
            paths = original,module.REPORT,module.WORK,module.LOCK
        by_role[role] = {}
        for group in groups:
            rows,pins = reference.load_group(kind,role,group,*paths,module)
            by_role[role][group] = rows
            packets.update(pins)
        values[role] = np.array([[by_role[role][g][i][key] for i in ids] for g in groups],dtype=np.int8)
    rng = np.random.default_rng(plan["seed"])
    draws = rng.integers(len(ids),size=(plan["draws"],len(ids)))
    counts, paired = {}, {}
    for role, vals in values.items():
        counts[role] = {"strict_total":int(vals.sum()),"both_strict":int(vals.all(0).sum()),
                        "wordings":{g:{"strict":int(vals[i].sum()),
                                       "execution_or_answer":sum(x["correct"] for x in by_role[role][g].values()),
                                       "natural_eos":sum(x["finish"]=="eos" for x in by_role[role][g].values())}
                                    for i,g in enumerate(groups)}}
    new = values[control.ROLE]
    for role in ROLES[1:]:
        old = values[role]
        change = new-old
        points = 100*change.mean(0)
        both = 100*(new.all(0).astype(int)-old.all(0).astype(int))
        paired[role] = {
            "control_minus_reference_pp":float(points.mean()),
            "ci95_pp":np.quantile(points[draws].mean(1),[.025,.975]).tolist(),
            "gain_loss_by_wording":{g:{"gain":int((change[i]>0).sum()),"loss":int((change[i]<0).sum())}
                                   for i,g in enumerate(groups)},
            "both_wordings_control_minus_reference_pp":float(both.mean()),
            "both_wordings_ci95_pp":np.quantile(both[draws].mean(1),[.025,.975]).tolist(),
            "same_tokens_and_stop":sum(
                (by_role[control.ROLE][g][i]["tokens"],by_role[control.ROLE][g][i]["finish"]) ==
                (by_role[role][g][i]["tokens"],by_role[role][g][i]["finish"]) for g in groups for i in ids),
        }
    out = report/"comparison.json"
    write_json(out,{"protocol_sha256":sha(lock),"physical_receipt_sha256":sha(control.RECEIPT),
                    "analysis_source_sha256":sha(Path(__file__)),"tasks":len(ids),
                    "counts":counts,"matched_control_pairs":paired,"verified_packets":packets})
    print(out,sha(out),counts,paired,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=tuple(reference.BENCHMARKS))
    sub = parser.add_subparsers(dest="stage",required=True)
    generation = sub.add_parser("run")
    generation.add_argument("group")
    generation.add_argument("--gpu",type=int,required=True)
    sub.add_parser("compare")
    args = parser.parse_args()
    if args.stage == "run":
        run(args.kind,args.group,args.gpu)
    else:
        compare(args.kind)


if __name__ == "__main__":
    main()
