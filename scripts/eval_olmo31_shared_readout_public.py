"""Cold-check frozen shared-readout weights on the complete public code endpoints."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from scripts import audit_olmo31_static_body_public as public
from scripts import fit_olmo31_long_math_guard as long
from scripts import olmo31_minimum_shared_readout as minimum
from scripts.ifeval_run import sha, verify, write_json

LOCAL = long.REPORT.parent.parent / "shared_row_modes" / "static_readout" / "native"
GROUPS = ("code", "signature")
FAMILIES = ("native_two_rows", "minimum_three_rows")


def freeze(family):
    base, benchmark, archive = public.freeze()
    if family == FAMILIES[0]:
        sources = {role: LOCAL / f"physical_{role}.json" for role in ("fit", "control")}
        report, work = LOCAL / "public_code", long.WORK / "two_row_public_code"
        parent = public.REPORT
        reference = {group: parent / f"{group}.json" for group in GROUPS}
        models = {role: long.READ(path) for role, path in sources.items()}
    else:
        sources = {"registered_models": minimum.MODELS}
        report, work = minimum.REPORT / "public_code", minimum.WORK / "public_code"
        reference = {group: long.REPORT / "evaluation" / "long_guard" / f"{group}.json"
                     for group in GROUPS}
        models = long.READ(minimum.MODELS)["models"]
    report.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = report / "protocol.json"
    plan = {
        "pins": {str(path): sha(path) for path in (Path(__file__), public.LOCK, *sources.values(),
                                                  *reference.values())},
        "roles": list(models),
        "scope": "Original frozen native B8 public code and signature cases, compared against the immediate "
                 "parent of each frozen joint counterpart. Verify full cold token sequences and completion.",
    }
    with (report / "protocol.lease").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if lock.exists() and long.READ(lock) != plan:
            raise ValueError("The public paired artifact or reference changed")
        if not lock.exists():
            write_json(lock, plan)
    return base, benchmark, archive, report, work, lock, models, reference


def bundle(receipt):
    data = long.READ(receipt)
    verify(data["raw"], data["sha256"])
    return {group: {r["id"]: r for r in rows} for group, rows in long.READ(data["raw"]).items()}


def compare(report, lock, benchmark, archive, models, refs):
    results = {}
    for label in models:
        results[label] = {}
        for part in GROUPS:
            latest = report / label / f"{part}.json"
            if not latest.is_file():
                continue
            verify(lock, long.READ(latest)["protocol_sha256"])
            if long.READ(latest)["model"] != models[label]["shards"]:
                raise ValueError("Public outcome used another physical artifact")
            old, new = bundle(refs[part]), bundle(latest)
            for group, (_, _, _, _, metric) in public.cases(benchmark, archive, part).items():
                a, b = old[group], new[group]
                if a.keys() != b.keys():
                    raise ValueError("Frozen public output ID sets differ")
                results[label][group] = {
                    "parent": sum(r[metric] for r in a.values()),
                    "candidate": sum(r[metric] for r in b.values()),
                    "gains": sum(bool(b[k][metric]) and not a[k][metric] for k in a),
                    "losses": sum(bool(a[k][metric]) and not b[k][metric] for k in a),
                    "exact_tokens_stop": sum((a[k]["tokens"], a[k]["finish"]) ==
                                             (b[k]["tokens"], b[k]["finish"]) for k in a),
                    "cases": len(a),
                }
    write_json(report / "comparison.json", {"protocol_sha256": sha(lock), "results": results})
    print(results, flush=True)


def run(base, benchmark, archive, report, work, lock, model, role, gpu):
    out, raw = report / role, work / role
    out.mkdir(exist_ok=True)
    raw.mkdir(exist_ok=True, mode=0o700)
    lease = long.parent.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with patch.multiple(public, LOCK=lock, REPORT=out, WORK=raw), patch.object(
            public.hold, "model_spec", lambda *_: model
        ):
            for group in GROUPS:
                receipt = out / f"{group}.json"
                if receipt.exists():
                    old = long.READ(receipt)
                    verify(lock, old["protocol_sha256"])
                    verify(old["raw"], old["sha256"])
                    if old["model"] != model["shards"]:
                        raise ValueError("Existing public data used another model")
                else:
                    public.run(base, benchmark, archive, gpu, group)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=FAMILIES)
    cli.add_argument("role", help="Registered role or compare")
    cli.add_argument("--gpu", type=int, default=3)
    args = cli.parse_args()
    base, benchmark, archive, report, work, lock, models, refs = freeze(args.family)
    if args.role == "compare":
        compare(report, lock, benchmark, archive, models, refs)
    else:
        run(base, benchmark, archive, report, work, lock, models[args.role], args.role, args.gpu)
