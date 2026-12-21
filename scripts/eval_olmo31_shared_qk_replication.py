"""Run the previously frozen shared Q/K artifact on the independent distance cohort."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import eval_olmo31_distance_arithmetic_replication as original
from scripts import eval_olmo31_lag_operator_swaps as stats
from scripts import export_olmo31_shared_qk_residual as factor
from scripts.ifeval_run import sha, verify

REPORT, WORK = factor.REPORT / "arithmetic_replication", factor.WORK / "arithmetic_replication"
LOCK, ROLE = REPORT / "protocol.json", factor.ROLE
NATIVE, READ, WRITE = original.NATIVE, factor.READ, factor.WRITE
ACTION, LARGER, JOINT = "action_exchange_5098", "same_head_1612", "joint_repair_5098"
REF_RESULT = original.REPORT / "comparison_frequency_repair_5098_matched_control_5098_joint_repair_5098.json"


def freeze():
    old = original.freeze()
    proof = READ(factor.RECEIPT)
    verify(factor.LOCK, proof["protocol_sha256"])
    verify(original.LOCK, READ(REF_RESULT)["protocol_sha256"])
    spec = proof["models"][ROLE]
    parent = old["models"][ACTION]
    if spec["parameters"] > parent["parameters"] or (
        spec["metadata"]["tokenizer.json"] != parent["metadata"]["tokenizer.json"]
    ):
        raise ValueError("The factor arm differs from the frozen budget or tokenizer")
    paths = (Path(__file__), Path(original.__file__), Path(NATIVE.__file__), original.LOCK,
             original.ROWS, REF_RESULT, factor.LOCK, factor.RECEIPT)
    contract = old | {
        "pins": {str(p): sha(p) for p in paths},
        "models": old["models"] | {ROLE: spec},
        "scope": "Supplementary replication arm declared after the six-arm results. The fixed factor artifact "
                 "was constructed independently of this bank, with zero samples. Keep all original B8 packets "
                 "and their answer/EOS definitions. Compare against action, the wider same-head reference "
                 "and the identical-FFN exact-row funded artifact. No model weights are changed after enrollment.",
    }
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    WRITE(LOCK, contract)
    return contract


def run(plan, group, gpu):
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        patch.multiple(NATIVE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=original.ROWS,
                       load_variable=load_shared_qk_residual),
        lease.open("a") as handle,
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        NATIVE.run(plan, ROLE, group, gpu)


def comparison(plan):
    original_plan = READ(original.LOCK)
    archived = READ(REF_RESULT)["packets"]
    rows = READ(original.ROWS)
    results, packets = {}, {}
    for r in (ROLE, ACTION, LARGER, JOINT):
        new = r == ROLE
        path, work, lock = (REPORT, WORK, LOCK) if new else (original.REPORT, original.WORK, original.LOCK)
        with patch.multiple(NATIVE, REPORT=path, WORK=work, LOCK=lock, ROWS=original.ROWS):
            _, digest = NATIVE.model_for(plan if new else original_plan, r)
            views = {}
            for g in NATIVE.GROUPS:
                output = {}
                for start in range(0, len(rows[g]), plan["batch"]):
                    ids = [case["id"] for case in rows[g][start:start + plan["batch"]]]
                    packet, _ = NATIVE.packet_paths(r, g, start)
                    if not new:
                        verify(packet, archived[str(packet)])
                    raw = NATIVE.read_result(r, g, start, digest, ids)
                    output.update((x["id"], x) for x in raw)
                    packets[str(packet)] = sha(packet)
                views[g] = [output[q["id"]] for q in rows[g]]
            results[r] = views
    counts = {r: {g: {"strict": sum(x["strict"] for x in book),
                     "exact": sum(x["correct"] for x in book),
                     "eos": sum(x["finish"] == "eos" for x in book)}
                  for g, book in a.items()} for r, a in results.items()}
    n = len(rows[NATIVE.GROUPS[0]])
    draws = np.random.default_rng(plan["seed"]).integers(n, size=(plan["draws"], n))
    paired = {}
    for r in (ACTION, LARGER, JOINT):
        dist = np.array([[int(x["strict"]) - int(y["strict"])
                          for x, y in zip(results[ROLE][g], results[r][g], strict=True)]
                         for g in NATIVE.GROUPS])
        paired[r] = {k: stats.paired(v, draws) for k, v in zip(
            ("near", "far", "pooled", "far_minus_near"), (dist[0], dist[1], dist.mean(0), dist[1] - dist[0]),
            strict=True,
        )}
        paired[r]["far_gains_losses"] = [int((dist[1] > 0).sum()), int((dist[1] < 0).sum())]
    path = REPORT / "comparison.json"
    WRITE(path, {"protocol_sha256": sha(LOCK), "counts": counts, "paired": paired, "packets": packets})
    print(path, sha(path), counts, paired, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    sub.add_parser("compare")
    gen = sub.add_parser("run")
    gen.add_argument("group", choices=NATIVE.GROUPS)
    gen.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "run":
        run(plan, args.group, args.gpu)
    elif args.stage == "compare":
        comparison(plan)
    else:
        print(LOCK, sha(LOCK), flush=True)
