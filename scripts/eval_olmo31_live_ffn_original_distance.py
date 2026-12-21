"""Extend the frozen live-FFN model onto the disjoint original distance cohort."""

import argparse
from unittest.mock import patch

import numpy as np

from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from scripts import eval_olmo31_global_qk_original_distance as protocol
from scripts import eval_olmo31_live_ffn_funding as evaluation
from scripts.ifeval_run import sha, verify

fit = evaluation.fit
REPORT, WORK = fit.REPORT / "original_distance", fit.WORK / "original_distance"
LOCK = REPORT / "protocol.json"
AR, NATIVE, READ, ROLE = protocol.old, protocol.NATIVE, fit.READ, fit.ROLE


def freeze():
    with patch.multiple(protocol, REPORT=REPORT, WORK=WORK, LOCK=LOCK, __file__=__file__,
                        ARMS={ROLE: (fit, load_independent_qk_residual)}):
        return protocol.freeze()


def run(plan, group, gpu):
    with patch.multiple(protocol, REPORT=REPORT, WORK=WORK, LOCK=LOCK,
                        ARMS={ROLE: (fit, load_independent_qk_residual)}):
        protocol.run(plan, ROLE, group, gpu)


def compare(plan):
    frozen_global = READ(protocol.LOCK)
    prev = READ(protocol.REPORT / "comparison.json")
    verify(protocol.LOCK, prev["protocol_sha256"])
    old = READ(AR.LOCK)
    independent = evaluation.LIVE_PARENT
    locations = {
        ROLE: (REPORT, WORK, LOCK, plan),
        independent: (protocol.REPORT, protocol.WORK, protocol.LOCK, frozen_global),
        AR.ACTION: (AR.REPORT, AR.WORK, AR.LOCK, old), AR.LARGER: (AR.REPORT, AR.WORK, AR.LOCK, old),
    }
    banks = READ(AR.ROWS)
    ids = [r["id"] for r in banks[NATIVE.GROUPS[0]]]
    if any([r["id"] for r in banks[g]] != ids for g in NATIVE.GROUPS):
        raise ValueError("Original near and far question order differs")
    raw, evidence = {}, {}
    for role, (report, work, lock, spec) in locations.items():
        with patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=AR.ROWS):
            raw[role], packets = protocol.rep.gather(spec, role, ids)
        if role != ROLE and any(prev["packets"][p] != h for p, h in packets.items()):
            raise ValueError("Changed original external reference packet bytes")
        evidence |= packets
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    names = ("near", "far", "pooled", "far_minus_near")

    def views(points):
        return points[0], points[1], points.mean(0), points[1] - points[0]

    result = {"protocol_sha256": sha(LOCK),
              "counts": {r: {m: dict(zip(names[:2], x.sum(1).tolist(), strict=True)) for m, x in d.items()}
                         for r, d in raw.items()},
              "paired": {r: {metric: evaluation.contrast(a, b, draws) for metric, a, b in
                             zip(names, views(raw[ROLE]["strict"]), views(other["strict"]), strict=True)}
                         for r, other in raw.items() if r != ROLE}, "packets": evidence}
    fit.WRITE(REPORT / "comparison.json", result)
    print(result["counts"], result["paired"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "run", "compare"))
    p.add_argument("--group", choices=NATIVE.GROUPS)
    p.add_argument("--gpu", type=int, choices=(4, 5))
    args = p.parse_args()
    plan = freeze()
    if args.stage == "run":
        if args.group is None or args.gpu is None:
            p.error("Specify the archived arithmetic group and assigned GPU")
        run(plan, args.group, args.gpu)
    elif args.stage == "compare":
        compare(plan)
    else:
        print(LOCK, sha(LOCK), flush=True)
