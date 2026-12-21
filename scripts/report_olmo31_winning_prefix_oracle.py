"""Quantify archive complementarity with or without prompt-specific information."""

from pathlib import Path

import numpy as np

from scripts import audit_olmo31_winning_prefix_splice as replay
from scripts.ifeval_run import sha, verify, write_json


def load_group(group, ids, plan):
    scores = {}
    for role in replay.ROLES:
        p = replay.old.READ(replay.old.REPORT / f"{role}_{group}.json")
        verify(replay.old.LOCK, p["protocol_sha256"])
        verify(Path(p["raw"]), p["raw_sha256"])
        outputs = {q["id"]: q for q in replay.old.READ(p["raw"])["rows"]}
        if outputs.keys() != set(ids) or p["model"] != plan["sources"][role]:
            raise ValueError("An archive role is missing cases or has a different checkpoint")
        scores[role] = np.array([int(outputs[i][replay.score_field(group)]) for i in ids])
    return scores


def two_fold(roles, groups, ids):
    # Each prompt style's teacher selectivity is estimated on the opposite fold of underlying tasks.
    folds = np.array([replay.old.order("archive-router-diagnostic", i)[0] % 2 for i in ids])
    route = []
    who = []
    for scores in groups:
        selected = np.empty(len(ids), dtype=int)
        plans = {}
        for held in (0, 1):
            field = (folds != held)
            if not np.any(field):
                raise ValueError("Both fixed folds need actual cases")
            best = max(roles, key=lambda role: (scores[role][field].mean(), role == replay.RECIPIENT))
            selected[~field] = scores[best][~field]
            plans[str(held)] = best
        who.append(plans)
        route.append(selected)
    return np.mean(route, axis=0), who


def report():
    plan = replay.freeze()
    cases = replay.old.READ(replay.old.CASES)
    rng = np.random.default_rng(replay.old.SEED)
    point, reps, decisions = {}, {}, {}
    for domain, names in (("math", ("math_canonical", "math_reordered")),
                          ("code", ("code_completion", "code_closed"))):
        ids = [r["id"] for r in cases[names[0]]]
        if ids != [r["id"] for r in cases[names[1]]]:
            raise ValueError("Underlying question order differs")
        first, second = [load_group(name, ids, plan) for name in names]
        averages = {role: (first[role] + second[role]) * .5 for role in replay.ROLES}
        methods = averages.copy()
        decisions[domain] = {}
        for name, pool in (("teachers_only", (replay.RECIPIENT, "code")), ("with_midpoint", replay.ROLES)):
            methods[f"oracle_same_role_both_prompts_{name}"] = np.maximum.reduce([averages[r] for r in pool])
            methods[f"oracle_separate_per_prompt_{name}"] = (
                np.maximum.reduce([first[r] for r in pool]) + np.maximum.reduce([second[r] for r in pool])
            ) * .5
            routed, disclosure = two_fold(pool, (first, second), ids)
            methods[f"two_fold_prompt_only_{name}"] = routed
            decisions[domain][name] = dict(zip(names, disclosure, strict=True))
        draws = rng.integers(0, len(ids), size=(30000, len(ids)))
        point[domain] = {role: float(100 * row.mean()) for role, row in methods.items()}
        reps[domain] = {role: 100 * row[draws].mean(1) for role, row in methods.items()}
    macro = {r: .5 * (point["math"][r] + point["code"][r]) for r in point["math"]}
    bootstrap = {r: .5 * (reps["math"][r] + reps["code"][r]) for r in reps["math"]}
    best_teacher = max(macro[r] for r in (replay.RECIPIENT, "code"))
    best_by_draw = np.maximum(bootstrap[replay.RECIPIENT], bootstrap["code"])
    comparisons = {r: {"point_pp": value - best_teacher, "paired_ci95_pp":
                       np.quantile(bootstrap[r] - best_by_draw, [.025, .975]).tolist()}
                   for r, value in macro.items()}
    write_json(replay.REPORT / "archive_complementarity.json", {
        "splice_protocol_sha256": sha(replay.LOCK), "script_sha256": sha(Path(__file__)),
        "point_percent": point | {"macro": macro}, "comparisons": comparisons,
        "two_fold_choices": decisions, "notes": "Oracle values use scored answers retrospectively and only bound "
        "mixtures that reselect these observed outputs. Two-fold prompt-only selection fits a discrete role on "
        "the opposite question fold. No result is an independently deployable fixed-weight checkpoint.",
    })
    print(macro, flush=True)


if __name__ == "__main__":
    report()
