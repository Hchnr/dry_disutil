"""Describe shared and distinct program failures across previously sealed factor artifacts."""

from pathlib import Path
from statistics import median
from unittest.mock import patch

from scripts import eval_olmo31_late_rank_qk_residual as trial
from scripts.ifeval_run import sha, verify

CODE, READ, WRITE = trial.code, trial.READ, trial.WRITE


def first_change(a, b):
    x, y = a["tokens"], b["tokens"]
    first = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
    return None if x == y else first


def report():
    suite = "public_humaneval"
    plan = trial.freeze(suite)
    report, work, lock = trial.roots(suite)
    source = report / "comparison.json"
    archived = READ(source)
    verify(lock, archived["protocol_sha256"])
    old = trial.code_references()
    wanted = (CODE.ACTION, trial.local_code.ROLE, trial.independent.ROLE, trial.shared.ROLE)
    locations = {r: old[r][:3] for r in wanted} | {r: (plan, work, lock) for r in trial.ROLES}
    obs = {}
    for role, (scope, directory, protocol) in locations.items():
        with patch.multiple(CODE, WORK=directory, LOCK=protocol):
            for position in scope["packets"]:
                verify(CODE.packet_path(role, position), archived["private_packet_sha256"][role][position])
            obs[role] = [row for p in scope["packets"] for row in CODE.read_packet(role, p, scope)["rows"]]
    names = [r["id"] for r in obs[CODE.ACTION]]
    if len(set(names)) != len(names) or any([a["id"] for a in rows] != names for rows in obs.values()):
        raise ValueError("The paired packets no longer have an identical problem order")
    established = {r for r, row in zip(names, obs[CODE.ACTION], strict=True) if CODE.verdict(row, "execution")}
    failures, gains, divergence = {}, {}, {}
    for role, rows in obs.items():
        if role == CODE.ACTION:
            continue
        correct = {r for r, row in zip(names, rows, strict=True) if CODE.verdict(row, "execution")}
        failures[role], gains[role] = established - correct, correct - established
        changed = [first_change(a, b) for a, b in zip(obs[CODE.ACTION], rows, strict=True)]
        divergence[role] = {}
        for label, ids in (("lost", failures[role]), ("all", set(names))):
            indices = [a for r, a in zip(names, changed, strict=True) if r in ids and a is not None]
            divergence[role][label] = {"changed_sequences": len(indices),
                                       "median_first_changed_token": median(indices) if indices else None}
    pairs = {f"{a}__{b}": len(failures[a] & failures[b]) for i, a in enumerate(failures)
             for b in tuple(failures)[i + 1:]}
    result = {
        "public_comparison_sha256": sha(source), "programs": len(names), "action_execution": len(established),
        "lost": {r: len(v) for r, v in failures.items()}, "gains": {r: len(v) for r, v in gains.items()},
        "common_lost_to_all_factor_arms": len(set.intersection(*failures.values())),
        "not_retained_by_at_least_one_factor_arm": len(set.union(*failures.values())),
        "all_factor_arms_gain": len(set.intersection(*gains.values())),
        "pairs_lost_in_both": pairs, "first_generated_token_change": divergence,
        "scope": "Descriptive fixed-slice overlap. It cannot by itself separate the common FFN funding cuts "
                 "from effects of the restored high-band Q/K coordinates. Token indexes are zero-based.",
    }
    target = report / "overlap.json"
    WRITE(target, result)
    print(Path(target), sha(target), result, flush=True)


if __name__ == "__main__":
    report()
