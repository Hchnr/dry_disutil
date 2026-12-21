"""Evaluate both complete teacher endpoints on the same fixed-shape 64-case panel."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_fixed_shape_decode as fixed
from scripts.ifeval_run import sha, verify, write_json

REPORT = fixed.REPORT / "actual_teachers"
WORK = fixed.WORK / "actual_teachers"
LOCK = REPORT / "protocol.json"
ROLES = ("anchor", "think")
BATCH = 8


def freeze():
    reference = fixed.freeze()
    prior = fixed.posterior.freeze()
    if LOCK.is_file():
        plan = fixed.READ(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan
    dependencies = (
        Path(__file__), Path(fixed.__file__), fixed.LOCK, fixed.REPORT / "result.json",
        fixed.posterior.LOCK, fixed.old.panel.CASES,
    )
    stable = fixed.READ(fixed.REPORT / "result.json")
    verify(fixed.LOCK, stable["protocol_sha256"])
    if not stable["strict_policy_exact"]:
        raise ValueError("The primary comparison did not qualify under schedule changes")
    plan = reference | {
        "pins": {str(p): sha(p) for p in dependencies},
        "models": {role: prior["sources"][role] for role in ROLES},
        "scope": "Secondary comparison against both frozen complete teachers using the same 64 already "
                 "exposed cases, fixed physical B8, run order, BF16 route, prompts, and stop rules. "
                 "Compare the two fixed-geometry test students to the strongest actual teacher, "
                 "reselecting that endpoint per paired bootstrap draw. No selected or modified weights.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not LOCK.exists():
            write_json(LOCK, plan)
        elif fixed.READ(LOCK) != plan:
            raise ValueError("Concurrent workers constructed different protocols")
    return plan


def load(plan, role, gpu):
    spec = plan["models"][role]
    path = Path(spec["path"])
    for f, expected in spec["shards"].items():
        verify(path / f, expected)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    for rows in fixed.READ(fixed.old.panel.CASES).values():
        for row in rows:
            if tokenizer.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError("The endpoint does not share the frozen task token IDs")
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    model = fixed.old.BASE.common.load_model(path, device)
    if sum(t.numel() for t in model.parameters()) != plan["parameters"]:
        raise ValueError("The teacher must have the exact same capacity")
    return model, tokenizer


def run(plan, role, gpu):
    with (fixed.posterior.WORK.parent.parent / f"cuda{gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        with patch.multiple(fixed, LOCK=LOCK, WORK=WORK, REPORT=REPORT, load=load):
            fixed.prove(plan, role, gpu)
            fixed.score(plan, role, BATCH, gpu)


def summarize(plan):
    rng = np.random.default_rng(plan["seed"])
    rates, sampled, counts = {}, {}, {}
    for domain, cases in fixed.READ(fixed.old.panel.CASES).items():
        ids = [q["id"] for q in cases]
        draws = rng.integers(0, len(ids), (plan["draws"], len(ids)))
        counts[domain] = {}
        for role in (*fixed.ROLES, *ROLES):
            if role in ROLES:
                with patch.multiple(fixed, LOCK=LOCK, WORK=WORK, REPORT=REPORT):
                    rows = fixed.read_score(role, domain, BATCH)
            else:
                rows = fixed.read_score(role, domain, BATCH)
            if set(rows) != set(ids):
                raise ValueError("The actual endpoints must cover the same frozen cases")
            flags = np.array([rows[k]["strict"] for k in ids], dtype=bool)
            counts[domain][role] = {"strict": int(flags.sum()), "n": len(ids)}
            rates[role] = rates.get(role, 0.) + float(flags.mean()) * 50
            sampled[role] = sampled.get(role, 0.) + flags[draws].mean(1) * 50
    best = max(rates[r] for r in ROLES)
    boot = np.maximum(sampled[ROLES[0]], sampled[ROLES[1]])
    pairs = {role: {"points": rates[role] - best,
                    "ci95_pp": np.quantile(sampled[role] - boot, [.025, .975]).tolist()}
             for role in fixed.ROLES}
    result = {"protocol_sha256": sha(LOCK), "counts": counts, "macro_pct": rates,
              "relative_to_best_complete_teacher": pairs}
    write_json(REPORT / "result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "summarize"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    plan = freeze()
    if args.action == "run":
        if args.role is None or args.gpu is None:
            parser.error("--role and --gpu must be provided")
        run(plan, args.role, args.gpu)
    if args.action == "summarize":
        summarize(plan)
