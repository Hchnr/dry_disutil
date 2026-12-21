"""Cold-evaluate both physical opening-row directions on unchanged math prompts."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import eval_olmo31_clause_math_row_transplant as row
from scripts import eval_olmo31_paired_format_readout as evaluation
from scripts.ifeval_run import sha, verify, write_json

REPORT = row.REPORT / "math_protection"
WORK = row.WORK / "math_protection"
LOCK = REPORT / "protocol.json"
GROUPS = ("math_canonical", "math_reordered")
READ = evaluation.READ


def register():
    p = evaluation.freeze()
    b = READ(row.BUILD)
    verify(row.LOCK, b["protocol_sha256"])
    p = p | {"fixed": p["fixed"] | b["artifacts"]}
    source = (Path(__file__), evaluation.LOCK, evaluation.native.LOCK, row.LOCK, row.BUILD)
    protocol = {"pins": {str(q): sha(q) for q in source}, "groups": list(GROUPS),
                "scope": "Use the same original public math words, shape, budgets, and natural EOS "
                         "scoring for both physical row directions and the original Math3.1 archive."}
    if LOCK.exists():
        if READ(LOCK) != protocol:
            raise ValueError("Frozen mathematical protection changed")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, protocol)
    return p


def run(p, role, device):
    selected = {k: v for k, v in evaluation.prompts("official").items() if k in GROUPS}
    with patch.multiple(evaluation, REPORT=REPORT, WORK=WORK, LOCK=LOCK, prompts=lambda _: selected):
        evaluation.run(p, "official", role, device)


def packets(p, role, group):
    original = role == "math31"
    folder = (evaluation.native.REPORT if original else REPORT / "official") / role
    lock = evaluation.native.LOCK if original else LOCK
    results = {}
    for path in sorted(folder.glob(f"{group}_*.json")):
        r = READ(path)
        verify(lock, r["protocol_sha256"])
        verify(r["raw"], r["sha256"])
        if r["model"] != p["fixed"][role]:
            raise ValueError("A math outcome did not use the registered checkpoint")
        for q in READ(r["raw"]):
            if q["id"] in results:
                raise ValueError("Duplicate math case in native packet")
            results[q["id"]] = q
    expected = {q["id"] for q in evaluation.prompts("official")[group]}
    if set(results) != expected:
        raise ValueError("Math comparison is incomplete")
    return results


def report(p):
    roles = ("math31", *row.ROLES)
    book = {role: {g: packets(p, role, g) for g in GROUPS} for role in roles}
    keys = sorted(book["math31"][GROUPS[0]])
    if any(set(values) != set(keys) for groups in book.values() for values in groups.values()):
        raise ValueError("Math wordings do not pair at the question level")
    rng = np.random.default_rng(48319)
    draws = rng.integers(len(keys), size=(30000, len(keys)))
    result = {}
    for role, groups in book.items():
        stats = {}
        differences = np.zeros(len(keys))
        for g in GROUPS:
            base, current = book["math31"][g], groups[g]
            old = np.array([base[q]["strict"] for q in keys], dtype=float)
            new = np.array([current[q]["strict"] for q in keys], dtype=float)
            differences += (new-old)/len(GROUPS)
            stats[g] = {"n": len(keys), "strict": int(new.sum()),
                        "correct": sum(current[q]["correct"] for q in keys),
                        "token_list_match": sum(current[q]["tokens"] == base[q]["tokens"] for q in keys),
                        "gain": int(np.count_nonzero(new>old)), "loss": int(np.count_nonzero(new<old))}
        stats["paired_difference_pp"] = float(differences.mean()*100)
        stats["ci95_pp"] = np.quantile(differences[draws].mean(axis=1)*100, (.025, .975)).tolist()
        result[role] = stats
    write_json(REPORT / "comparison.json", {"protocol_sha256": sha(LOCK), "results": result})
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", "report", *row.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    parent = register()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    elif args.role == "report":
        report(parent)
    else:
        lease = evaluation.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(parent, args.role, device)
