"""Join each weighted OLMo band with its exact frozen teacher and parent scores."""

from pathlib import Path

import numpy as np
from eval_olmo_vocab_tail_parent_metric import FROZEN, LOCK, NEW, PARENT_WORK, ROLES, ROOT, SEED, WORK, locked
from eval_olmo_vocab_tail_radius import read, result_row, table, verify

from drydistill.eval_data import sha256
from drydistill.eval_run import save


def report():
    plan = locked()
    files = {role: WORK / f"{role}.json" for role in ROLES}
    runs = {}
    lock_sha = sha256(LOCK)
    for role, file in files.items():
        data = read(file)
        verify(LOCK, data["plan_sha256"])
        runs[role] = data["rows"]
    for role in ("parent", "teacher"):
        files[f"previous_{role}"] = PARENT_WORK / f"{role}.json"
        verify(files[f"previous_{role}"], plan["past_scores"][role])
    files["teacher_first_two"] = Path(plan["original_teacher_archive"])
    verify(files["teacher_first_two"], plan["past_scores"]["first_teacher"])
    historic_teacher = read(files["teacher_first_two"])["records"]
    runs["teacher"].update({tag: historic_teacher[tag] for tag in ("pg19", "c4")})
    prior_teacher = read(files["previous_teacher"])["rows"]
    runs["teacher"]["fresh_c4"] = prior_teacher["fresh_c4"]
    prior_parent = read(files["previous_parent"])["rows"]
    runs["parent"].update({tag: prior_parent[tag] for tag in FROZEN})
    entries = []
    for a, b in (("weighted", "teacher"), ("weighted", "parent"), ("parent", "teacher")):
        rng = np.random.default_rng(SEED)
        for cohort in (*FROZEN, NEW):
            row, _ = result_row(cohort, a, b, runs[a][cohort], runs[b][cohort], rng, plan)
            entries.append(row)
    table(ROOT / "summary.csv", entries)
    table(ROOT / "per_document.csv", [
        {"role": role, "cohort": cohort, **row}
        for role, groups in runs.items() for cohort, docs in groups.items() for row in docs
    ])
    bounds = {r["cohort"]: r["upper"] for r in entries if r["role"] == "weighted" and r["reference"] == "teacher"}
    gain = next(
        r["upper"] for r in entries if r["cohort"] == NEW and r["role"] == "weighted" and r["reference"] == "parent"
    )
    decision = {
        "plan_sha256": lock_sha,
        "reporter_sha256": sha256(Path(__file__)),
        "raw_sha256": {role: sha256(file) for role, file in files.items()},
        "teacher_upper": bounds,
        "new_vs_parent_upper": gain,
        "strict_pass": max(bounds.values()) <= plan["gate"]["all_teacher_upper_le"]
        and gain < plan["gate"]["new_vs_parent_upper_lt"],
        "archive_join": "Old teacher: PG-19 and fixed C4 use the first two original cohorts. The previous 96 C4 "
                        "documents use the previous parent run's same-document teacher, as proven by IDs and lengths.",
    }
    save(ROOT / "decision.json", decision)
    print(decision, flush=True)


if __name__ == "__main__":
    report()
