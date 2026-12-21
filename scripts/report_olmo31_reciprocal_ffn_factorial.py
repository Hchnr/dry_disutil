"""Pair native factorial outcomes and quantify attention-by-FFN interactions."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_reciprocal_ffn_factorial as evaluation
from scripts.ifeval_run import sha, verify, write_json

study, prior = evaluation.study, evaluation.original
OUT = study.REPORT / "paired_factorial.json"
ARMS = (study.BASE, study.ATTN, study.FFN, study.ROLE)


def scores(folder, protocol, registry, registry_key, names, models):
    verified = []
    plan = study.read(protocol)
    expected = [case["id"] for case in plan["cases"]]
    result = {}
    for name in names:
        file = folder / f"{name}.json"
        raw = study.read(file)
        verify(protocol, raw["protocol_sha256"])
        verify(registry, raw[registry_key])
        if raw["role"] != name or raw["model"] != models[name]:
            raise ValueError(f"Frozen model registration differs for {file}")
        rows = {case["id"]: case for case in raw["rows"]}
        if set(rows) != set(expected) or len(raw["rows"]) != len(expected):
            raise ValueError(f"Coverage mismatch for {file}")
        result[name] = [rows[key] for key in expected]
        verified.append(file)
    return result, expected, verified


def condition(panel, name):
    if panel == "math":
        return lambda q: bool(q["strict"]) if name == "primary" else bool(q["exact"])
    return lambda q: q["verdict"] == "pass" and (name == "primary" or q["finish"] == "eos")


def summarize(values, indexes):
    return {role: (float(rows.mean()), rows[indexes].mean(1)) for role, rows in values.items()}


def interval(point, sample):
    return {"pp": 100 * float(point), "paired95_pp": (100 * np.quantile(sample, [.025, .975])).tolist()}


def factorial(metric):
    points, samples = (np.asarray([metric[key][i] for key in ARMS]) for i in (0, 1))
    contrasts = {"attention_alone": (-1, 1, 0, 0), "ffn_alone": (-1, 0, 1, 0),
                 "addition_on_attention": (0, -1, 0, 1), "addition_on_ffn": (0, 0, -1, 1),
                 "joint_vs_anchor": (-1, 0, 0, 1), "interaction": (1, -1, -1, 1)}
    out = {name: interval(np.asarray(weights) @ points, np.asarray(weights) @ samples)
           for name, weights in contrasts.items()}
    full_teacher = [metric[r] for r in study.TEACHERS]
    t_point = max(point for point, _ in full_teacher)
    t_sample = np.maximum.reduce([draws for _, draws in full_teacher])
    out["joint_vs_best_complete_teacher"] = interval(points[-1] - t_point, samples[-1] - t_sample)
    return out


def changes(values, ids):
    anchor, joint = values[study.BASE], values[study.ROLE]
    return {"gains": [k for k, delta in zip(ids, joint - anchor, strict=True) if delta == 1],
            "losses": [k for k, delta in zip(ids, joint - anchor, strict=True) if delta == -1]}


def run():
    config, mm, cm = evaluation.register()
    primary = {}
    refs = [Path(__file__), evaluation.REG, study.MATH_PROTO, study.CODE_PROTO, study.MATH_REG, study.CODE_REG]
    work = (("math", study.MATH_PROTO, prior.MATH_RAW, evaluation.MATH_RAW, prior.MATH_DIR / "checkpoints.json",
             study.MATH_REG, "model_registry_sha256", mm),
            ("code", study.CODE_PROTO, prior.CODE_RAW, evaluation.CODE_RAW, prior.CODE_DIR / "checkpoints.json",
             study.CODE_REG, "registry_sha256", cm))
    panels = {}
    for panel, protocol, src, own, old_reg, new_reg, key, registry in work:
        archived, ids, originals = scores(src, protocol, old_reg, key, (study.BASE, study.ATTN, *study.TEACHERS),
                                           registry["models"])
        model, native_ids, additions = scores(own, protocol, new_reg, key, study.NATIVE_ROLES, registry["models"])
        if ids != native_ids:
            raise ValueError("Factorial arrays differ in their frozen order")
        refs += [old_reg, *originals, *additions]
        rng = np.random.default_rng(study.freeze()["bootstrap_seed"] + int(panel == "code"))
        draws = rng.integers(len(ids), size=(study.freeze()["bootstrap_draws"], len(ids)))
        panels[panel] = {"n": len(ids)}
        for m in ("primary", "secondary"):
            passed = {r: np.asarray([condition(panel, m)(q) for q in rows], dtype=np.int8)
                      for r, rows in (archived | model).items()}
            result = summarize(passed, draws)
            panels[panel][m] = {"counts": {k: int(v.sum()) for k, v in passed.items()},
                                "contrasts": factorial(result), "anchor_pairs": changes(passed, ids)}
            if m == "primary":
                primary[panel] = result
    joint = {r: tuple((a + b) / 2 for a, b in zip(primary["math"][r], primary["code"][r], strict=True))
             for r in study.ROLES}
    scored = {"pins": {str(p): sha(p) for p in refs}, "cohorts": config["cases"], "panels": panels,
              "equal_domain_percent": {k: 100 * p for k, (p, _) in joint.items()}, "joint": factorial(joint),
              "scope": "Pair bootstrap within each historical cohort. Interaction is joint−attention−FFN+anchor. "
                       "Best complete teacher is re-evaluated in each resample, using equal task-domain weights."}
    write_json(OUT, scored)
    print(scored["equal_domain_percent"], scored["joint"], flush=True)
    return scored


if __name__ == "__main__":
    run()
