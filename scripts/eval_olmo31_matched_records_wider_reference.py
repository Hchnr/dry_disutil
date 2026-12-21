"""Score the published 1.612% same-head reference on the sealed matched-records bank."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_distance_matched_records as prior
from scripts.ifeval_run import sha, verify

REPORT, WORK = prior.REPORT / "wider_reference", prior.WORK / "wider_reference"
LOCK = REPORT / "protocol.json"
READ, WRITE, NATIVE, ROLE = prior.READ, prior.WRITE, prior.NATIVE, prior.old.LARGER


def freeze():
    original = prior.freeze()
    wider = prior.old.freeze()["models"][ROLE]
    if wider["metadata"]["tokenizer.json"] != original["models"][prior.old.ACTION]["metadata"]["tokenizer.json"]:
        raise ValueError("The wider reference differs in tokenizer")
    paths = (Path(__file__), prior.LOCK, prior.ROWS, prior.old.LOCK)
    plan = original | {
        "pins": {str(p): sha(p) for p in paths}, "models": original["models"] | {ROLE: wider},
        "scope": "Add a previously frozen same-head width anchor. Do not modify the primary matched-record "
                 "protocol, candidates, registered contrasts, or decode and grading settings.",
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, plan)
    return plan


def run(plan, group, gpu):
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        patch.multiple(NATIVE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=prior.ROWS),
        lease.open("a") as handle,
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        NATIVE.run(plan, ROLE, group, gpu)


def compare(plan):
    ids = [r["id"] for r in READ(prior.ROWS)[NATIVE.GROUPS[0]]]
    archive = READ(prior.REPORT / "comparison.json")
    verify(prior.LOCK, archive["protocol_sha256"])
    with patch.multiple(NATIVE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=prior.ROWS):
        reference, receipts = prior.rep.gather(plan, ROLE, ids)
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    counts = {ROLE: {k: dict(zip(("near", "far"), a.sum(1).tolist(), strict=True)) for k, a in reference.items()}}
    effects = {}
    with patch.multiple(NATIVE, REPORT=prior.REPORT, WORK=prior.WORK, LOCK=prior.LOCK, ROWS=prior.ROWS):
        for role in prior.ROLES:
            scores, pins = prior.rep.gather(READ(prior.LOCK), role, ids)
            if any(archive["packets"][p] != h for p, h in pins.items()):
                raise ValueError("A paired primary packet changed")
            counts[role] = {k: dict(zip(("near", "far"), a.sum(1).tolist(), strict=True)) for k, a in scores.items()}
            near, far = scores["strict"] - reference["strict"]
            effects[role] = {n: prior.rep.paired(a, draws) for n, a in (
                ("near", near), ("far", far), ("pooled", (near + far) * .5), ("far_minus_near", far - near),
            )}
            effects[role]["pooled_wider_noninferior"] = (
                effects[role]["pooled"]["ci95_pp"][0] >= plan["noninferiority_lower_pp"]
            )
    result = {"protocol_sha256": sha(LOCK), "wider_reference": ROLE, "counts": counts,
              "wider_reference_packets": receipts, "paired": effects}
    path = REPORT / "comparison.json"
    WRITE(path, result)
    print(path, sha(path), counts, effects, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "compare"))
    cli.add_argument("--group", choices=NATIVE.GROUPS)
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "run":
        if args.group is None or args.gpu is None:
            cli.error("Specify the frozen arithmetic group and GPU")
        run(plan, args.group, args.gpu)
    elif args.stage == "compare":
        compare(plan)
