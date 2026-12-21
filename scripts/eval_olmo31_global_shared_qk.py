"""Compare a globally allocated shared basis to fixed local and independent factors."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import eval_olmo31_global_independent_qk as primary
from scripts import export_olmo31_global_shared_qk as artifact
from scripts.ifeval_run import sha, verify

REPORT, WORK = artifact.REPORT / "arithmetic_replication", artifact.WORK / "arithmetic_replication"
LOCK, ROLE = REPORT / "protocol.json", artifact.ROLE
AR, NATIVE, READ, WRITE = primary.arithmetic, primary.NATIVE, primary.READ, artifact.WRITE


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for p, digest in plan["pins"].items():
            verify(p, digest)
        return plan
    local = primary.local_math
    baseline = AR.freeze()
    previous = READ(artifact.RECEIPT)
    verify(artifact.LOCK, previous["protocol_sha256"])
    spec = previous["models"][ROLE]
    action = baseline["models"][AR.ACTION]
    if spec["parameters"] > action["parameters"] or (
        spec["metadata"]["tokenizer.json"] != action["metadata"]["tokenizer.json"]
    ):
        raise ValueError("Global shared comparison differs in the parameter or tokenizer budget")
    expected_base = READ(artifact.local.RECEIPT)["models"][artifact.local.ROLE]["shards"][artifact.local.MODEL]
    if spec["shards"][artifact.local.MODEL] != expected_base:
        raise ValueError("Global shared comparison differs in base BF16 weights")
    paths = (Path(__file__), Path(primary.__file__), artifact.LOCK, artifact.RECEIPT, AR.LOCK, AR.ROWS,
             local.LOCK, primary.MATH_LOCK, local.REPORT / "comparison.json",
             primary.MATH_REPORT / "comparison.json")
    plan = baseline | {
        "pins": {str(p): sha(p) for p in paths},
        "models": baseline["models"] | {ROLE: spec},
        "scope": "Supplementary already frozen weight-only shared global factor. Paired native replication "
                 "packets against the layer-local shared factor and globally allocated independent factor. "
                 "All three use the identical BF16 base shard and explicit restoration gains.",
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, plan)
    return plan


def run(plan, group, gpu):
    with patch.multiple(primary, ROLE=ROLE, MATH_REPORT=REPORT, MATH_WORK=WORK, MATH_LOCK=LOCK,
                        load_independent_qk_residual=load_shared_qk_residual):
        primary.run_math(plan, group, gpu)


def compare(plan):
    local = primary.local_math
    bank = READ(AR.ROWS)
    ids = [r["id"] for r in bank[NATIVE.GROUPS[0]]]
    if any([row["id"] for row in bank[g]] != ids for g in NATIVE.GROUPS):
        raise ValueError("Archived near and far episode order differs")
    refs = {
        primary.ROLE: (primary.MATH_LOCK, primary.MATH_REPORT, primary.MATH_WORK,
                       primary.MATH_REPORT / "comparison.json"),
        primary.LOCAL: (local.LOCK, local.REPORT, local.WORK, local.REPORT / "comparison.json"),
        AR.ACTION: (AR.LOCK, AR.REPORT, AR.WORK, local.REF_RESULT),
        AR.WIDE: (AR.LOCK, AR.REPORT, AR.WORK, local.REF_RESULT),
    }
    endpoints, evidence = {}, {}
    for role in (ROLE, *refs):
        lock, report, work, receipt = (LOCK, REPORT, WORK, None) if role == ROLE else refs[role]
        with patch.multiple(NATIVE, LOCK=lock, REPORT=report, WORK=work, ROWS=AR.ROWS):
            endpoints[role], packets = AR.gather(plan if role == ROLE else READ(lock), role, ids)
        if receipt is not None:
            archived = READ(receipt)["packets"]
            if any(archived[p] != digest for p, digest in packets.items()):
                raise ValueError("An archived comparison packet changed")
        evidence |= packets
    counts = {r: {k: dict(zip(("near", "far"), array.sum(1).tolist(), strict=True))
                  for k, array in v.items()} for r, v in endpoints.items()}
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    effects = {}
    for role in refs:
        near, far = endpoints[ROLE]["strict"] - endpoints[role]["strict"]
        effects[role] = {label: AR.paired(delta, draws) for label, delta in (
            ("near", near), ("far", far), ("pooled", (near + far) / 2), ("far_minus_near", far - near),
        )}
    out = {"protocol_sha256": sha(LOCK), "counts": counts, "paired": effects, "packets": evidence}
    WRITE(REPORT / "comparison.json", out)
    print(counts, effects, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "compare"))
    parser.add_argument("--group", choices=NATIVE.GROUPS)
    parser.add_argument("--gpu", type=int, choices=(2, 3), default=3)
    args = parser.parse_args()
    baseline = freeze()
    if args.stage == "run":
        if args.group is None:
            raise ValueError("Specify the archived near or far group")
        run(baseline, args.group, args.gpu)
    elif args.stage == "compare":
        compare(baseline)
    else:
        print(LOCK, sha(LOCK), flush=True)
