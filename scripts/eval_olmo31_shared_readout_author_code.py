"""Compare a frozen shared-readout model on the original independent code questions."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_static_body_holdout as author
from scripts.ifeval_run import sha, verify, write_json

READ = author.phase.READ


def flags(row):
    return row["strict"] and row["strict_format"]


def qualify(receipt, field):
    meta = READ(receipt)
    model = meta["models"][field] if field else meta
    if not model["shards"] or model["parameters"] != 7_298_011_136:
        raise ValueError("Expected dense shared-readout weight inventory")
    for filename, digest in model["shards"].items():
        verify(Path(model["path"]) / filename, digest)
    return model


def score(base, plan, report, workspace, lock, model, role, gpu, parent):
    lease = author.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with patch.multiple(author, REPORT=report, WORK=workspace, LOCK=lock), patch.object(
            author, "model_spec", lambda *_: model
        ):
            author.run(base, plan, role, gpu)
    output, paired, pins = {}, {}, {}
    for view in plan["views"]:
        before, after = author.REPORT / f"{parent}_{view}.json", report / f"{role}_{view}.json"
        pins.update((str(p), sha(p)) for p in (before, after))
        reference, updated = READ(before), READ(after)
        verify(author.LOCK, reference["protocol_sha256"])
        verify(lock, updated["protocol_sha256"])
        verify(reference["raw"], reference["sha256"])
        verify(updated["raw"], updated["sha256"])
        a, b = [{q["id"]: q for q in READ(record["raw"])} for record in (reference, updated)]
        if a.keys() != b.keys() or updated["shards"] != model["shards"]:
            raise ValueError("The code arms did not use the identical frozen case set")
        paired[view] = {k: int(flags(b[k])) - int(flags(a[k])) for k in a}
        output[view] = {
            "parent_strict": sum(flags(q) for q in a.values()),
            "candidate_strict": sum(flags(q) for q in b.values()),
            "gains": sum(d == 1 for d in paired[view].values()),
            "losses": sum(d == -1 for d in paired[view].values()),
            "exact_tokens_stop": sum((a[k]["tokens"], a[k]["finish"]) ==
                                     (b[k]["tokens"], b[k]["finish"]) for k in a),
            "cases": len(a),
        }
    ids = sorted(paired[plan["primary"][0]])
    contrasts = 100*np.array([[paired[v][k] for k in ids] for v in plan["primary"]]).mean(0)
    choices = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["resamples"], len(ids)))
    result = {"protocol_sha256": sha(lock), "packets": pins, "per_prompt": output,
              "primary_difference_pp": float(contrasts.mean()),
              "primary_ci95_pp": np.quantile(contrasts[choices].mean(1), [.025, .975]).tolist()}
    write_json(report / "comparison.json", result)
    print(role, output, result["primary_ci95_pp"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role")
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--key")
    cli.add_argument("--gpu", type=int, default=3)
    cli.add_argument("--parent", default="forward", choices=("forward", "math_forward"))
    args = cli.parse_args()
    base, plan = author.freeze()
    model = qualify(args.receipt, args.key)
    report = args.receipt.parent / "author_code" / args.role
    work = author.WORK / args.role
    report.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = report / "protocol.json"
    parents = [author.REPORT / f"{args.parent}_{view}.json" for view in plan["views"]]
    frozen = {"pins": {str(f): sha(f) for f in (Path(__file__), args.receipt, author.LOCK, *parents)},
              "shards": model["shards"], "role": args.role,
              "scope": "Apply the original independent author's frozen native code scoring contract."}
    if lock.exists() and READ(lock) != frozen:
        raise ValueError("Frozen independent code model or reference changed")
    if not lock.exists():
        write_json(lock, frozen)
    score(base, plan, report, work, lock, model, args.role, args.gpu, args.parent)
