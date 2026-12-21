"""Pair the three FFN-only arms against their exact dense source."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_projected_axes_matched as paired
from scripts import eval_olmo31_transport_validation as code
from scripts import export_olmo31_ffn_quadratic_budget as artifacts
from scripts.ifeval_run import sha, verify, write_json

DENSE = "math31_ffn_dense_source"
ROLES = (DENSE, *artifacts.ROLES)
BANKS = {"fourth": fourth, "code24": code}
GROUPS = {"fourth": native.GROUPS, "code24": code.GROUPS}
PAIRS = [(DENSE, r) for r in artifacts.ROLES] + [
    (artifacts.ROLE_SLICE, artifacts.ROLE_LINEAR),
    (artifacts.ROLE_SLICE, artifacts.ROLE_QUADRATIC),
    (artifacts.ROLE_LINEAR, artifacts.ROLE_QUADRATIC),
]


def freeze(kind):
    bank = BANKS[kind]
    original = bank.freeze()
    construction = artifacts.freeze()
    output, work = artifacts.REPORT / kind, artifacts.WORK / kind
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = output / "protocol.json"
    contract = original | {
        "models": original["models"] | {DENSE: construction["source"]}, "ffn_compared_roles": list(ROLES),
        "ffn_pins": {str(p): sha(p) for p in (Path(__file__), bank.LOCK, artifacts.LOCK)},
        "ffn_scope": "Original prompts, token IDs, decoder and bootstrap. Compare all three frozen FFN-only "
                     "students against the exact uncompressed source and each other. Admit none by these scores.",
    }
    with (work / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not lock.exists():
            write_json(lock, contract)
        if native.read(lock) != contract:
            raise ValueError("An existing FFN-only evaluation contract changed")
    return bank, contract, output, work, lock


def model_path(plan, output, work, lock, bank, role):
    if role == DENSE or (output / role / "model.json").exists():
        return
    receipt = native.read(artifacts.RECEIPT)
    verify(artifacts.LOCK, receipt["protocol_sha256"])
    verify(artifacts.REPORT / "layer_evidence.json", receipt["layer_evidence_sha256"])
    if (not receipt["non_ffn_bitwise_equal"] or not receipt["all_arms_same_ffn_indices"]
            or not receipt["zero_new_tokens"]):
        raise ValueError("The FFN reconstruction receipt is missing the required physical and data controls")
    with patch.multiple(native, REPORT=output, WORK=work, LOCK=lock, ROWS=bank.ROWS):
        native.register(plan, role, artifacts.RECEIPT, sha(artifacts.RECEIPT), role)


def run(kind, bank, plan, output, work, lock, role, group, gpu):
    model_path(plan, output, work, lock, bank, role)
    if kind == "code24":
        with patch.multiple(code, REPORT=output, WORK=work, LOCK=lock):
            code.run(plan, role, group, gpu)
    else:
        lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with lease.open("a") as card, patch.multiple(native, REPORT=output, WORK=work, LOCK=lock, ROWS=bank.ROWS):
            fcntl.flock(card, fcntl.LOCK_EX)
            native.run(plan, role, group, gpu)


def report(kind, bank, plan, output, work, lock):
    groups = GROUPS[kind]
    ids = [x["id"] for x in native.read(bank.ROWS)[groups[0]]]
    records, pins = {}, {}
    criterion = "joint" if kind == "code24" else "strict"
    for role in ROLES:
        records[role] = {}
        for group in groups:
            data, evidence = paired.load_group(kind, role, group, plan, output, work, lock, bank)
            if set(data) != set(ids):
                raise ValueError("The FFN arms did not answer the exact original paired IDs")
            records[role][group] = data
            pins.update(evidence)
    scores = {r: np.array([[a[g][i][criterion] for i in ids] for g in groups], dtype=np.int8)
              for r, a in records.items()}
    idx = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    comparisons = {}
    for baseline, candidate in PAIRS:
        diff = scores[candidate] - scores[baseline]
        delta = 100 * diff.mean(0)
        ci = np.quantile(delta[idx].mean(1), [.025, .975]).tolist()
        result = {"gains": int((diff > 0).sum()), "losses": int((diff < 0).sum()),
                  "delta_pp": float(delta.mean()), "ci95_pp": ci,
                  "same_tokens_and_stop": sum(
                      (records[baseline][g][i]["tokens"], records[baseline][g][i]["finish"]) ==
                      (records[candidate][g][i]["tokens"], records[candidate][g][i]["finish"])
                      for g in groups for i in ids)}
        if kind == "fourth":
            result["passes_floor"] = ci[0] >= plan["noninferiority_lower_pp"]
        comparisons[f"{candidate}_vs_{baseline}"] = result
    counts = {r: {"total": int(x.sum()), "both": int(x.all(axis=0).sum()),
                  "by_wording": [int(y) for y in x.sum(axis=1)]} for r, x in scores.items()}
    write_json(output / "comparison.json", {"protocol_sha256": sha(lock), "n_tasks": len(ids), "counts": counts,
                                           "comparisons": comparisons, "packet_sha256": pins})
    print(kind, counts, comparisons, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=tuple(BANKS))
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--group")
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    setup = freeze(args.suite)
    if args.stage == "run":
        if args.role is None or args.group not in GROUPS[args.suite] or args.gpu is None:
            cli.error("Provide a role, a valid wording, and a GPU for native replay")
        run(args.suite, *setup, args.role, args.group, args.gpu)
    elif args.stage == "report":
        report(args.suite, *setup)
    else:
        print(setup[-1], sha(setup[-1]), flush=True)
