"""Pair the new and archived APPS cohorts separately and verify math under each prefix cap."""

import numpy as np

from scripts import eval_olmo31_transfer_budget as experiment
from scripts.ifeval_run import sha, verify, write_json


def scores(values, repetitions, seed):
    x = np.asarray([values[role] for role in experiment.ROLES], dtype=float)
    ids = np.random.default_rng(seed).integers(x.shape[1], size=(repetitions, x.shape[1]))
    draws = 100 * x[:, ids].mean(2)
    point = 100 * x.mean(1)
    return point, draws, {r: int(a.sum()) for r, a in zip(experiment.ROLES, x, strict=True)}


def comparison(point, samples):
    indices = {role: i for i, role in enumerate(experiment.ROLES)}
    candidate = indices["fixed_masked"]
    refs = {"source_teachers": experiment.old.TEACHERS, "ties": ("ties",)}
    output = {}
    for label, choices in refs.items():
        selected = [indices[r] for r in choices]
        delta = samples[candidate] - samples[selected].max(0)
        output[label] = {"pp": float(point[candidate] - point[selected].max()),
                         "ci95_pp": np.quantile(delta, (.025, .975)).tolist()}
    return output


def run():
    protocol = experiment.freeze()
    source = experiment.REPORT / "scores.json"
    p = experiment.read(source)
    verify(experiment.LOCK, p["protocol_sha256"])
    reps, seed = (protocol["bootstrap"][x] for x in ("rounds", "seed"))
    cases = {}
    for domain in ("math", "code"):
        cases[domain] = {}
        for r in experiment.ROLES:
            verify(experiment.WORK / f"{r}_{domain}.json", p["native_raw_sha256"][r][domain])
            cases[domain][r] = experiment.evidence(protocol, r, domain)
    math = {}
    ids = [q["id"] for q in protocol["dataset"]["math"]]
    for limit in (512, 1024, 1536, 2048):
        values = {r: [row["correct"] and row["finish"] == "eos" and len(row["tokens"]) < limit
                      for row in (mapping[i] for i in ids)] for r, mapping in cases["math"].items()}
        if limit == 512:
            for role, mapping in cases["math"].items():
                assert all(value == (mapping[key]["clipped_correct"] and mapping[key]["clipped_eos"])
                           for key, value in zip(ids, values[role], strict=True))
        point, draws, counts = scores(values, reps, seed)
        math[limit] = {"counts": counts, "fixed_vs": comparison(point, draws)}
    mathematical_point, mathematical_draws = point, draws
    code = {}
    for cohort in ("new", "archived_held_out"):
        ids = [q["id"] for q in protocol["dataset"]["code"] if q["cohort"] == cohort]
        values = {r: [mapping[i]["correct"] for i in ids] for r, mapping in cases["code"].items()}
        point, draws, counts = scores(values, reps, seed + 1)
        code[cohort] = {"items": len(ids), "counts": counts, "fixed_vs": comparison(point, draws),
                        "with_new_math": comparison((point + mathematical_point) / 2, (draws + mathematical_draws) / 2)}
    payload = {"original_score_sha256": sha(source), "math_correct_eos": math, "code_cohorts": code}
    write_json(experiment.REPORT / "cohort_sensitivity.json", payload)
    print(payload, flush=True)


if __name__ == "__main__":
    run()
