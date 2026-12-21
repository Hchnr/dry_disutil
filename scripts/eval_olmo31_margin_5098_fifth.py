"""Pair the frozen 5.098% Math3.1 margin artifact with its 1.612% same-head control."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_body_head_factorial as source
from scripts import eval_olmo31_structured_arithmetic_holdout as fifth
from scripts.ifeval_run import sha, verify

REPORT, WORK = source.REPORT / "fifth", source.WORK / "fifth"
LOCK = REPORT / "protocol.json"
BASE, ROLE = "candidate_larger_compact", source.NEW_ROLES[1]
ORIGINAL_SHA = "509886a16a329720848f5cd925d4335209fc0c737709b4f734938de536b6fcbd"
BASE_ROLE_SHA = "1751847979a57d57ea7cf389e9850f0245b7d57ca63315f60f73765f5aad631f"
FACT_SHA = "6255ae0d82db4959db264d20d3a23d496c205701cc1235dcaa54db865f7e4c81"
REG_SHA = "8a8e8a4cbe90d9229aa2da4d7525a03558c0cccddb0aeac57e739b5d9311d02a"
READ, native = fifth.READ, fifth.native
DEVICES = dict(zip(native.GROUPS, (1, 2), strict=True))


def freeze():
    verify(fifth.LOCK, ORIGINAL_SHA)
    original = fifth.freeze()
    base_receipt = fifth.REPORT / BASE / "model.json"
    verify(base_receipt, BASE_ROLE_SHA)
    with patch.multiple(native, REPORT=fifth.REPORT, WORK=fifth.WORK, LOCK=fifth.LOCK, ROWS=fifth.ROWS):
        reference, _ = native.model_for(original, BASE)
    verify(source.LOCK, FACT_SHA)
    verify(source.REGISTRY, REG_SHA)
    factorial, new = READ(source.LOCK), READ(source.REGISTRY)
    verify(source.STRUCTURAL, new["receipt_sha256"])
    margin = new["models"]["margin"]
    if (
        factorial["fixed_models"][source.LOW]["margin"] != reference
        or new["pair_audit"]["head_sha256_by_role"]["margin"] != factorial["full_bf16_head_sha256"]["margin"]
        or new["pair_audit"]["actual_model_sha256"]["margin"] != margin["shards"][source.high_base.MODEL]
        or reference["metadata"]["tokenizer.json"] != margin["metadata"]["tokenizer.json"]
        or original["batch"] != 8
        or original["noninferiority_lower_pp"] != -5
        or any(shape["cap"] != 2048 for shape in original["shape"].values())
    ):
        raise ValueError(
            "The archive, two physically identical complete heads or frozen native layout changed"
        )
    plan = original | {
        "models": original["models"] | {ROLE: margin},
        "fifth_same_head_pins": {
            str(path): sha(path)
            for path in (Path(__file__), source.LOCK, source.REGISTRY, fifth.LOCK, base_receipt)
        },
        "fifth_same_head_reference": BASE,
        "fifth_same_head_scope": "One exact preselected candidate and the original same BF16 margin head "
        "on the 1.612 Math3.1 body. Reuse fifth prompts verbatim under original layout, stop, grading and "
        "noninferiority protocol. Bootstrap underlying task jointly over both wordings. Strata are diagnostic. "
        "Previously used fifth panel; independent of current construction and the fourth locality comparison.",
    }
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    source.write_once(LOCK, plan)
    return original, plan


def tally(original, plan):
    banks = READ(fifth.ROWS)
    ids = [row["id"] for row in banks[native.GROUPS[0]]]
    if len(ids) != 36 or any([row["id"] for row in banks[g]] != ids for g in native.GROUPS):
        raise ValueError("The fifth wordings must each cover the same 36 tasks in order")
    with patch.multiple(native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=fifth.ROWS):
        candidate, active = fifth.gather(plan, ROLE, ids)
    with patch.multiple(native, REPORT=fifth.REPORT, WORK=fifth.WORK, LOCK=fifth.LOCK, ROWS=fifth.ROWS):
        reference, old = fifth.gather(original, BASE, ids)
    arrays = {
        "all": np.ones(len(ids), dtype=bool),
        **{
            name: np.array([row["family"] in details["families"] for row in banks[native.GROUPS[0]]])
            for name, details in plan["strata"].items()
        },
    }
    result = {}
    for name, mask in arrays.items():
        a, b = candidate[:, mask], reference[:, mask]
        diffs = a - b
        change = 100 * diffs.mean(axis=0)
        draws = np.random.default_rng(plan["seed"]).integers(len(change), size=(plan["draws"], len(change)))
        ci = np.quantile(change[draws].mean(axis=1), [0.025, 0.975]).tolist()
        result[name] = {
            "n_tasks": int(mask.sum()),
            "candidate_strict_by_wording": a.sum(axis=1).tolist(),
            "reference_strict_by_wording": b.sum(axis=1).tolist(),
            "both_candidate": int(a.all(axis=0).sum()),
            "both_reference": int(b.all(axis=0).sum()),
            "gains": int((diffs > 0).sum()),
            "losses": int((diffs < 0).sum()),
            "delta_pp": float(change.mean()),
            "ci95_pp": ci,
        }
    result["all"]["passes_noninferiority"] = result["all"]["ci95_pp"][0] >= plan["noninferiority_lower_pp"]
    path = REPORT / "comparison.json"
    source.write_once(
        path,
        {
            "protocol_sha256": sha(LOCK),
            "role": ROLE,
            "reference": BASE,
            "wording_order": list(native.GROUPS),
            "paired": result,
            "packets": active | old,
        },
    )
    print(path, sha(path), result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--group", choices=native.GROUPS)
    args = cli.parse_args()
    original, plan = freeze()
    if args.stage == "run":
        if args.group is None:
            cli.error("Run requires an original wording")
        gpu = DEVICES[args.group]
        lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            lease.open("a") as device,
            patch.multiple(native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=fifth.ROWS),
        ):
            fcntl.flock(device, fcntl.LOCK_EX)
            native.run(plan, ROLE, args.group, gpu)
    elif args.stage == "report":
        tally(original, plan)
    else:
        print(LOCK, sha(LOCK), flush=True)
