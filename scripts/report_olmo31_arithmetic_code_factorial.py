"""Report code and math contrasts for four same-parent physical checkpoints."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_arithmetic_code_transport as full
from scripts.ifeval_run import sha, verify, write_json


joint, code, math = full.joint, full.code_eval, full.math_eval
study = full.study
REPORT = joint.REPORT
OUT = REPORT / "paired.json"


def code_scores():
    held = code.evaluation_protocol()
    cases = study.READ(Path(held["held"]))
    ids = [r["id"] for r in cases]
    families = sorted({r["family"] for r in cases})
    paired = {}
    refs = [code.HELD]
    for label, path in (
        ("base", code.REPORT / "fixed_masked_held.json"),
        ("code", code.REPORT / f"{code.fit.ROLE}_held.json"),
        ("math", REPORT / "cross_component_code.json"),
        ("joint", REPORT / "held_code.json"),
        ("code31", code.REPORT / "code31_held.json"),
        ("math31", code.REPORT / "math31_held.json"),
    ):
        rows = study.leases.pinned(path)["rows"]
        if any([r["id"] for r in shape] != ids for shape in rows.values()):
            raise ValueError("Code case order changed")
        paired[label] = np.array([a["strict"] and b["strict"] for a, b in zip(rows["1"], rows["4"], strict=True)])
        refs.append(path)
    starts = [np.flatnonzero([q["family"] == f for q in cases]) for f in families]
    clusters = {label: np.asarray([values[idx].mean() for idx in starts]) for label, values in paired.items()}
    return paired, clusters, ids, refs


def math_scores():
    frozen = math.freeze()
    ids = [q["id"] for q in frozen["cases"]]
    paired, refs = {}, [math.LOCK]
    for label, role in (("base", "fixed_masked"), ("math", math.MODEL), ("code31", "code31"), ("math31", "math31")):
        path = math.REPORT / f"{role}.json"
        info = study.READ(path)
        verify(math.LOCK, info["protocol_sha256"])
        verify(math.WORK / f"{role}_raw.json", info["raw_sha256"])
        if [q["id"] for q in info["rows"]] != ids:
            raise ValueError("Math case order changed")
        paired[label] = np.asarray([q["strict"] for q in info["rows"]], dtype=bool)
        refs.append(path)
    for label, name in (("code", "cross_component_math.json"), ("joint", "held_math.json")):
        path = REPORT / name
        rows = study.leases.pinned(path)["rows"]
        if [q["id"] for q in rows] != ids:
            raise ValueError("Math case order changed")
        paired[label] = np.asarray([math.BASE.prior.brief(q)["strict"] for q in rows], dtype=bool)
        refs.append(path)
    return paired, ids, refs


def confidence(delta):
    return (100 * np.quantile(delta, [.025, .975])).tolist()


def compare():
    program, grouped, c_ids, c_files = code_scores()
    arithmetic, m_ids, m_files = math_scores()
    choices = ("base", "code", "math", "joint", "code31", "math31")
    c_mean = {label: program[label].mean() for label in choices}
    m_mean = {label: arithmetic[label].mean() for label in choices}
    combined = {label: .5 * (c_mean[label] + m_mean[label]) for label in choices}
    rng = np.random.default_rng(202612201545)
    sample_c = rng.integers(len(grouped["joint"]), size=(20000, len(grouped["joint"])))
    sample_m = rng.integers(len(m_ids), size=(20000, len(m_ids)))
    rc = {label: grouped[label][sample_c].mean(axis=1) for label in choices}
    rm = {label: arithmetic[label][sample_m].mean(axis=1) for label in choices}
    both = {label: .5 * (rc[label] + rm[label]) for label in choices}
    intervals = {label: {"points": float(100 * (combined["joint"] - combined[label])),
                         "ci95": confidence(both["joint"] - both[label])}
                 for label in ("base", "code", "math")}
    intervals["best_teacher"] = {"points": float(100 * (combined["joint"] - max(combined["code31"], combined["math31"]))),
                                 "ci95": confidence(both["joint"] - np.maximum(both["code31"], both["math31"]))}
    counts = {label: {"code": int(program[label].sum()), "math": int(arithmetic[label].sum()),
                      "domain_macro_pct": float(100 * combined[label])} for label in choices}
    paired = {}
    for panel, rows, ids in (("code", program, c_ids), ("math", arithmetic, m_ids)):
        paired[panel] = {label: {"gains": [i for i, a, b in zip(ids, rows["joint"], rows[label]) if a and not b],
                                 "losses": [i for i, a, b in zip(ids, rows["joint"], rows[label]) if b and not a]}
                         for label in ("base", "code", "math")}
    factor = lambda values: values["joint"] - values["code"] - values["math"] + values["base"]
    interaction = {"code_pp": float(100 * factor(c_mean)), "math_pp": float(100 * factor(m_mean)),
                   "code_ci95": confidence(factor(rc)), "math_ci95": confidence(factor(rm))}
    refs = [Path(__file__), joint.LOCK, full.COLD, *c_files, *m_files]
    result = {"pins": {str(p): sha(p) for p in refs}, "counts": counts, "n_code": len(c_ids), "n_math": len(m_ids),
              "paired_joint": paired, "joint_macro_effect": intervals, "factorial_interaction": interaction}
    write_json(OUT, result)
    print(counts, intervals, interaction, flush=True)
    return result


if __name__ == "__main__":
    compare()
