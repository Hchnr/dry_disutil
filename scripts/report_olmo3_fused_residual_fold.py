"""Pair the cold compact candidate with checked same-device archived results."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import olmo3_fold_fused_compression_residual as fold
from scripts.ifeval_run import sha, verify, write_json

fresh, panel = fold.fresh, fold.panel
REPORT, WORK = fold.REPORT, fold.WORK
ROLES = {"fold4": (REPORT, "residual_fold_card4", fold.LOCK, 4),
         "fold7": (REPORT, "residual_fold_card7", fold.LOCK, 7),
         "compact4": (fresh.REPORT, "kl_budget", fresh.LOCK, 4),
         "compact7": (REPORT, "compact_parent_card7", fold.LOCK, 7),
         "dense7": (fresh.REPORT, "interp75", fresh.LOCK, 7)}
DRAWS, SEED = 20_000, 202612204954


def endpoint(role, domain, ids):
    report, name, protocol, device = ROLES[role]
    done = report / f"{name}_{domain}_completion.json"
    info = panel.read(done)
    verify(protocol, info["protocol_sha256"])
    raw_file = Path(info["raw_path"])
    verify(raw_file, info["raw_sha256"])
    raw = panel.read(raw_file)
    if raw["role"] != name or raw["domain"] != domain or raw["protocol_sha256"] != sha(protocol):
        raise ValueError("Mismatched pinned run metadata")
    rows = {q["id"]: q for q in raw["rows"]}
    if set(rows) != set(ids) or len(ids) != len(raw["rows"]) or len(ids) != info["n"]:
        raise ValueError(f"Wrong frozen input coverage in {role} {domain}")
    if any(q["strict"] != (q["correct"] and q["finish"] == "eos") for q in rows.values()):
        raise ValueError("Strict endpoint does not match the natural stop invariant")
    return [rows[i] for i in ids], {"receipt": str(done), "sha256": sha(done), "raw": info["raw_path"],
                                    "raw_sha256": info["raw_sha256"], "parameters": info["parameters"],
                                    "device": device}


def status(row, domain):
    if domain == "math":
        return fold.held.math_status(row)
    return row["finish"] + ("_correct" if row["correct"] else "_incorrect")


def compare(left, right):
    from collections import Counter

    rng = np.random.default_rng(SEED)
    old = panel.read(fresh.LOCK)
    verify(fresh.CASES, old["case_sha256"])
    trial = fold.freeze()
    verify(fresh.LOCK, trial["pins"][str(fresh.LOCK)])
    cases = panel.read(fresh.CASES)
    points, measured = [], {}
    for domain, qs in cases.items():
        ids = [q["id"] for q in qs]
        a, ap = endpoint(left, domain, ids)
        b, bp = endpoint(right, domain, ids)
        draws = rng.integers(0, len(ids), (DRAWS, len(ids)))
        strict = np.array([int(x["strict"]) - int(y["strict"]) for x, y in zip(a, b, strict=True)])
        raw = np.array([int(x["correct"]) - int(y["correct"]) for x, y in zip(a, b, strict=True)])
        points.append((strict.mean(), strict[draws].mean(axis=1)))
        metrics = lambda q: {"n": len(q), "strict": sum(r["strict"] for r in q),
                             "correct": sum(r["correct"] for r in q),
                             "eos": sum(r["finish"] == "eos" for r in q),
                             "generated_median": float(np.median([len(r["tokens"]) for r in q]))}
        measured[domain] = {"endpoints": {left: metrics(a), right: metrics(b)},
                            "paired_strict": fold.held.interval(strict, draws),
                            "paired_raw": fold.held.interval(raw, draws),
                            "gains": [i for i, d in zip(ids, strict, strict=True) if d > 0],
                            "losses": [i for i, d in zip(ids, strict, strict=True) if d < 0],
                            "transitions": dict(Counter(f"{status(y, domain)} -> {status(x, domain)}"
                                                         for x, y in zip(a, b, strict=True))),
                            "receipts": {left: ap, right: bp}}
    result = {"case_sha256": old["case_sha256"], "build_protocol_sha256": sha(fold.LOCK),
              "baseline_hardcoded_gpus_preserved": old["gpus"], "compared_endpoints": [left, right],
              "domains": measured, "strict_macro_delta_pp": 100 * float(np.mean([p[0] for p in points])),
              "strict_macro_95ci_pp": (100 * np.quantile(np.mean([p[1] for p in points], axis=0),
                                                         [.025, .975])).tolist()}
    output = REPORT / f"paired_{left}_vs_{right}.json"
    write_json(output, result)
    print(output, result["strict_macro_delta_pp"], result["strict_macro_95ci_pp"], flush=True)
    return result


def sequential_pair():
    from scripts import olmo3_check_sequential_fused_fold as experiment

    config = experiment.freeze()
    verify(experiment.LOCK, panel.read(experiment.RECEIPT)["protocol_sha256"])
    cases = Path(config["past_independent_casefile"])
    protocol = panel.read(fold.fresh.SOURCE / "heldout_comparison" / "protocol.json")
    with patch.multiple(fold.held, REPORT=experiment.REPORT, CASES=cases, LOCK=experiment.LOCK,
                        ROLES=("candidate_card7", "original_card4"), SEED=SEED + 1, DRAWS=DRAWS):
        fold.held.summarize(protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ROLES, "sequential"))
    parser.add_argument("reference", choices=ROLES, nargs="?")
    args = parser.parse_args()
    if args.arm == "sequential":
        sequential_pair()
    else:
        if args.reference is None:
            parser.error("A compact or dense reference endpoint is required")
        compare(args.arm, args.reference)
