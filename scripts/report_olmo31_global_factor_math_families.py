"""Audit arithmetic family counts from the same verified decoder receipts."""

import argparse
from pathlib import Path

from scripts import eval_olmo31_global_independent_qk as independent
from scripts import eval_olmo31_global_shared_qk as shared
from scripts.ifeval_run import sha, verify

AR, READ, WRITE = independent.arithmetic, independent.READ, independent.WRITE
SUITES = {
    "independent": (independent.MATH_REPORT, independent.MATH_LOCK),
    "shared": (shared.REPORT, shared.LOCK),
}


def summarize(suite):
    report, lock = SUITES[suite]
    comparison = report / "comparison.json"
    proof = READ(comparison)
    verify(lock, proof["protocol_sha256"])
    bank = READ(AR.ROWS)
    labels = {group: {item["id"]: item["family"] for item in rows} for group, rows in bank.items()}
    families = sorted(set(labels[AR.NATIVE.GROUPS[0]].values()))
    counts = {}
    for name, digest in proof["packets"].items():
        receipt = Path(name)
        verify(receipt, digest)
        role, group = receipt.parent.name, receipt.stem.rsplit("_", 1)[0]
        pdf = READ(receipt)
        verify(pdf["raw"], pdf["sha256"])
        terms = counts.setdefault(role, {}).setdefault(group, {f: [0, 0, 0] for f in families})
        for r in READ(pdf["raw"]):
            family = labels[group][r["id"]]
            terms[family][0] += 1
            terms[family][1] += int(r["correct"])
            terms[family][2] += int(r["strict"])
    if any(stats[0] != 12 for role in counts.values() for g in role.values() for stats in g.values()):
        raise ValueError("A family no longer contains exactly twelve frozen episodes per distance")
    out = {
        "scope": "Descriptive arithmetic-family subgroups on already generated endpoints. "
                 "The four 12-episode families are not separate confirmatory claims.",
        "pins": {str(p): sha(p) for p in (Path(__file__), lock, comparison, AR.ROWS)},
        "ordered_endpoints": ["task_count", "explicit_correct", "strict"],
        "families": counts,
    }
    target = report / "family_counts.json"
    WRITE(target, out)
    print(target, sha(target), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=SUITES)
    summarize(cli.parse_args().suite)
