"""Replicate both frozen 6.477% artifacts on the independently authored arithmetic bank."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from scripts import eval_olmo31_independent_ffn_frontier as frontier
from scripts import run_olmo31_independent_ffn_frontier_math as original_runner
from scripts.ifeval_run import sha, verify

ART, REP, NATIVE = frontier.artifact, frontier.replication, frontier.NATIVE
READ, WRITE = frontier.READ, frontier.WRITE
PARENT = frontier.PARENT
ARMS = ART.ARMS
ROLES = (*ARMS, PARENT, REP.ACTION, REP.WIDE)
REPORT = ART.ROOT / "arithmetic_replication"
WORK = ART.WORK / "arithmetic_replication"
LOCK = REPORT / "protocol.json"
PARENT_COMPARISON = frontier.independent.MATH_REPORT / "comparison.json"


def freeze():
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if LOCK.exists():
            plan = READ(LOCK)
            for path, digest in plan["pins"].items():
                verify(path, digest)
            return plan
        parent_plan = READ(frontier.independent.MATH_LOCK)
        verify(frontier.independent.MATH_LOCK, READ(PARENT_COMPARISON)["protocol_sha256"])
        for path in (REP.LOCK, REP.ROWS, Path(NATIVE.__file__)):
            verify(path, parent_plan["pins"][str(path)])
        rep_plan = READ(REP.LOCK)
        verify(REP.ROWS, rep_plan["rows_sha256"])
        rep_helper = Path(REP.__file__)
        verify(rep_helper, rep_plan["pins"][str(rep_helper)])
        original = frontier.freeze("math")
        parent = parent_plan["models"][PARENT]
        roles = {name: original["models"][name] for name in ARMS}
        for model in roles.values():
            if (model["parameters"] >= parent["parameters"]
                    or model["metadata"]["tokenizer.json"] != parent["metadata"]["tokenizer.json"]
                    or model["shards"][ART.FACTOR_FILE] != parent["shards"][ART.FACTOR_FILE]):
                raise ValueError("The selected checkpoint changed physical identity")
        if any(rep_plan[field] != original[field] for field in ("batch", "shape", "stops", "groups")):
            raise ValueError("The independent evaluation changes native decoder geometry")
        source = frontier.original_distance
        old, new = source.questions(READ(frontier.ARITH.ROWS)), source.questions(READ(REP.ROWS))
        if old & new:
            raise ValueError("An original question appears in the independent bank")
        _, _, original_lock = frontier.paths("math")
        files = (Path(__file__), Path(original_runner.__file__), ART.LOCK, ART.RECEIPT, original_lock,
                 frontier.ARITH.ROWS, frontier.independent.MATH_LOCK, PARENT_COMPARISON,
                 REP.LOCK, REP.ROWS, rep_helper, Path(NATIVE.__file__), Path(NATIVE.native.__file__))
        models = parent_plan["models"] | roles
        if models[NATIVE.BASE]["metadata"]["tokenizer.json"] != parent["metadata"]["tokenizer.json"]:
            raise ValueError("The native same-tokenizer validation reference changed")
        plan = rep_plan | {
            "pins": {str(path): sha(path) for path in files}, "models": models, "roles": list(ROLES),
            "scope": "Run both already-frozen 6.477% artifacts unmodified on the disjoint 48-pair bank. "
                     "Primary replication contrast is strict far (explicit answer and natural EOS) "
                     "versus the 5.098% parent. Near, the 1.612% reference, action, and same-mask fold "
                     "versus slice are prespecified checks. Use existing archived reference packets.",
        }
        WRITE(LOCK, plan)
        return plan


def run(plan, role, group, gpu):
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        patch.multiple(NATIVE, WORK=WORK, REPORT=REPORT, LOCK=LOCK, ROWS=REP.ROWS,
                       load_variable=load_independent_qk_residual),
        lease.open("a") as handle,
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        NATIVE.run(original_runner.model_identity(plan, role), role, group, gpu)


def collect(plan, groups):
    bank = READ(REP.ROWS)
    ids = [row["id"] for row in bank[NATIVE.GROUPS[0]]]
    if len(ids) != plan["n_underlying_tasks"] or any([r["id"] for r in bank[g]] != ids for g in groups):
        raise ValueError("Mismatched evaluation IDs for the paired replication")
    baseline = READ(REP.LOCK)
    parent_plan = READ(frontier.independent.MATH_LOCK)
    archived = READ(PARENT_COMPARISON)["packets"]
    locations = {name: (plan, REPORT, WORK, LOCK) for name in ARMS}
    locations[PARENT] = (parent_plan, frontier.independent.MATH_REPORT, frontier.independent.MATH_WORK,
                         frontier.independent.MATH_LOCK)
    locations |= {name: (baseline, REP.REPORT, REP.WORK, REP.LOCK) for name in (REP.ACTION, REP.WIDE)}
    outcomes, receipts = {}, {}
    for role, (cohort, reports, work, lock) in locations.items():
        with patch.multiple(NATIVE, REPORT=reports, WORK=work, LOCK=lock, ROWS=REP.ROWS, GROUPS=groups):
            outcomes[role], packets = REP.gather(cohort, role, ids)
        if role not in ARMS and any(archived[p] != d for p, d in packets.items()):
            raise ValueError("An archived replication reference packet changed")
        receipts |= packets
    return ids, outcomes, receipts


def compare(plan, group):
    groups = (group,) if group else NATIVE.GROUPS
    labels = ["near" if g == NATIVE.GROUPS[0] else "far" for g in groups]
    ids, results, evidence = collect(plan, groups)
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    counts = {
        role: {key: dict(zip(labels, values.sum(axis=1).tolist(), strict=True)) for key, values in book.items()}
        for role, book in results.items()
    }
    paired = {}
    for role in ARMS:
        paired[role] = {}
        for control, scored in results.items():
            if role == control:
                continue
            differences = results[role]["strict"] - scored["strict"]
            endpoints = dict(zip(labels, differences, strict=True))
            if len(groups) == 2:
                near, far = differences
                endpoints |= {"pooled": (near + far) / 2, "far_minus_near": far - near}
            paired[role][control] = {key: REP.paired(values, draws) for key, values in endpoints.items()}
            for key in labels:
                values = endpoints[key]
                paired[role][control][key]["gains_losses"] = [int((values > 0).sum()), int((values < 0).sum())]
    path = REPORT / (f"{labels[0]}_comparison.json" if group else "comparison.json")
    WRITE(path, {"protocol_sha256": sha(LOCK), "counts": counts, "paired": paired, "packets": evidence})
    print(path, sha(path), {name: score["strict"] for name, score in counts.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "compare"))
    cli.add_argument("--role", choices=ARMS)
    cli.add_argument("--group", choices=NATIVE.GROUPS)
    cli.add_argument("--gpu", type=int, choices=(6, 7))
    args = cli.parse_args()
    torch.set_num_threads(4)
    protocol = freeze()
    if args.stage == "run":
        if args.role is None or args.group is None or args.gpu is None:
            cli.error("Specify a frozen role, arithmetic group and GPU")
        run(protocol, args.role, args.group, args.gpu)
    elif args.stage == "compare":
        compare(protocol, args.group)
    else:
        print(LOCK, sha(LOCK), flush=True)
