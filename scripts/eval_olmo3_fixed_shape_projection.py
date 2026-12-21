"""Recheck the frozen 56-case head projection with controlled native arithmetic."""

import argparse
import fcntl
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo3_shape_projected_readout as native
from scripts.ifeval_run import sha, verify, write_json

REPORT = native.REPORT.parent / "fixed_shape_reassessment"
WORK = native.WORK.parent / "fixed_shape_reassessment"
LOCK = REPORT / "protocol.json"
ROLES = ("mixed", "paired", "projected", "anchor", "think")
BATCH = 8


def freeze():
    source = native.freeze()
    if LOCK.is_file():
        plan = native.exp.READ(LOCK)
        for path, expected in plan["pins"].items():
            verify(Path(path), expected)
        return plan
    cases = native.exp.READ(native.CASES)
    longest = max(len(row["input_ids"]) for rows in cases.values() for row in rows)
    dependencies = [
        Path(__file__), Path("src/drydistill/olmo_fixed_shape_decode.py"),
        Path(native.__file__), native.LOCK, native.CASES, native.exp.OUT,
        *(native.REPORT / f"{role}_b{BATCH}_{domain}_completion.json"
          for role in ROLES for domain in native.DOMAINS),
    ]
    result = source | {
        "pins": {str(p): sha(p) for p in dependencies},
        "fixed_shape": {"physical_batch": BATCH, "prompt_bucket": 64,
                        "max_prompt": ((longest + 63) // 64) * 64},
        "roles": list(ROLES),
        "scope": "Repeat the existing sealed 56 tasks strictly for inference attribution. Preserve checkpoints, "
                 "actual evaluators, prompt IDs, token budgets, and EOS. Compare the physical projected readout "
                 "and dose-matched paired readout with the interpolation and both actual teachers. Contrast "
                 "the relative edit scores between fixed-shape execution and the recorded native B8 policy. "
                 "The tasks have been exposed and are not new evidence of task generalization.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not LOCK.exists():
            write_json(LOCK, result)
        elif native.exp.READ(LOCK) != result:
            raise ValueError("Concurrent workers constructed different protocols")
    return result


def run(plan, role, gpu):
    constructor = partial(FixedShapeDecoder, **plan["fixed_shape"])
    with (
        patch.multiple(native, LOCK=LOCK, REPORT=REPORT, WORK=WORK),
        patch.object(native.previous.prior, "Decoder", constructor),
    ):
        native.run(plan, role, BATCH, gpu)


def summarize(plan):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    samples = {variant: {r: 0. for r in ROLES} for variant in ("native", "fixed")}
    rates = {variant: {r: 0. for r in ROLES} for variant in samples}
    metrics = {}
    for domain, cases in native.exp.READ(native.CASES).items():
        ids = [q["id"] for q in cases]
        draws = rng.integers(0, len(ids), (plan["bootstrap_draws"], len(ids)))
        metrics[domain] = {}
        for role in ROLES:
            a = native.load(role, BATCH, domain)
            with patch.multiple(native, LOCK=LOCK, REPORT=REPORT, WORK=WORK):
                b = native.load(role, BATCH, domain)
            if set(a) != set(b) or set(a) != set(ids):
                raise ValueError("Rechecking arithmetic changed task coverage")
            stats = {"n": len(ids)}
            for variant, rows in (("native", a), ("fixed", b)):
                strict = np.array([rows[k]["strict"] for k in ids], dtype=bool)
                stats[variant] = int(strict.sum())
                samples[variant][role] = samples[variant][role] + strict[draws].mean(1) * 50
                rates[variant][role] += float(strict.mean()) * 50
            stats["exact_trajectories"] = sum(all(a[k][f] == b[k][f] for f in ("tokens", "finish")) for k in ids)
            metrics[domain][role] = stats
    gaps = {}
    for role in ("paired", "projected"):
        shifts, points = {}, {}
        for variant in samples:
            shifts[variant] = samples[variant][role] - samples[variant]["mixed"]
            points[variant] = rates[variant][role] - rates[variant]["mixed"]
        gaps[role] = {
            variant: {"pp": points[variant], "ci95_pp": np.quantile(shifts[variant], [.025, .975]).tolist()}
            for variant in samples
        }
        gaps[role]["fixed_minus_native_gap"] = {
            "pp": points["fixed"] - points["native"],
            "ci95_pp": np.quantile(shifts["fixed"] - shifts["native"], [.025, .975]).tolist(),
        }
    teachers = np.maximum(samples["fixed"]["anchor"], samples["fixed"]["think"])
    strongest = max(rates["fixed"]["anchor"], rates["fixed"]["think"])
    gaps["projected"]["fixed_vs_best_actual_teacher"] = {
        "pp": rates["fixed"]["projected"] - strongest,
        "ci95_pp": np.quantile(samples["fixed"]["projected"] - teachers, [.025, .975]).tolist(),
    }
    result = {"protocol_sha256": sha(LOCK), "domains": metrics, "rates": rates, "paired": gaps}
    write_json(REPORT / "result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "summarize"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    plan = freeze()
    if args.action == "run":
        if args.role is None or args.gpu is None:
            cli.error("running requires --role and --gpu")
        run(plan, args.role, args.gpu)
    if args.action == "summarize":
        summarize(plan)
