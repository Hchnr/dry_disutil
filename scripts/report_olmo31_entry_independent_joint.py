"""Compare the same five physical checkpoints across the independent task pools."""

from collections import Counter
from pathlib import Path

import numpy as np

from scripts import audit_olmo31_premature_rate_train as trial
from scripts.ifeval_run import sha, verify, write_json

MATH, CODE = (trial.REPORT / name for name in ("blind128", "independent_apps_code"))
OUT = trial.REPORT / "shared_answer_readout" / "entry_vs_eos" / "physical" / "independent_joint.json"
TMP = Path("/tmp/dry_disutil_20261218")
ROLES = ("code31", "math31", "fixed_masked", "candidate", "mean_control")
read = trial.read


def load(folder, work, artifacts, registry_key, metric):
    plan, registry, scores = [folder / x for x in ("protocol.json", "checkpoints.json", "scores.json")]
    p, reg, summary = map(read, (plan, registry, scores))
    verify(plan, summary["protocol_sha256"])
    verify(registry, summary[registry_key])
    verify(plan, reg["protocol_sha256"])
    if set(reg["models"]) != set(ROLES):
        raise ValueError("Unexpected registered checkpoint inventory")
    ids = [r["id"] for r in p["cases"]]
    values = {}
    for role in ROLES:
        raw = TMP / work / f"{role}.json"
        verify(raw, summary[artifacts][role])
        record = read(raw)
        verify(plan, record["protocol_sha256"])
        verify(registry, record[registry_key])
        if record["model"] != reg["models"][role] or record["role"] != role:
            raise ValueError("A trace does not match its frozen checkpoint")
        if Counter(r["id"] for r in record["rows"]) != Counter(ids):
            raise ValueError("The exact frozen example coverage differs")
        by_id = {r["id"]: r for r in record["rows"]}
        values[role] = np.array([metric(by_id[i]) for i in ids], dtype=np.int8)
    return reg["models"], values


def contrast(point, samples):
    return {"pp": 100 * float(point), "paired95_pp": (100 * np.quantile(samples, (.025, .975))).tolist()}


def main():
    models_m, math = load(MATH, "olmo31_gsm_train_blind128", "raw_sha256", "model_registry_sha256",
                          lambda row: row["strict"])
    models_c, code = load(CODE, "olmo31_two_row_apps_gate", "artifact_sha256", "registry_sha256",
                          lambda row: row["verdict"] == "pass")
    if models_m != models_c:
        raise ValueError("The math and code ran different physical checkpoints")
    rng = np.random.default_rng(20261219)
    n_math, n_code = len(math["code31"]), len(code["code31"])
    math_draw, code_draw = (rng.integers(n, size=(10000, n)) for n in (n_math, n_code))
    point, boot, models = {}, {}, {}
    for role in ROLES:
        point[role] = (math[role].mean() + code[role].mean()) / 2
        boot[role] = (math[role][math_draw].mean(1) + code[role][code_draw].mean(1)) / 2
        models[role] = {"strict_math": int(math[role].sum()), "executable_code": int(code[role].sum()),
                        "joint_percent": 100 * float(point[role])}
    best_point = max(point["code31"], point["math31"])
    best_draw = np.maximum(boot["code31"], boot["math31"])
    comparisons = {}
    for role in ("candidate", "mean_control", "fixed_masked"):
        keys = ("fixed_masked", "mean_control", "code31") if role == "candidate" else ("code31",)
        comparisons[role] = {name: contrast(point[role] - point[name], boot[role] - boot[name]) for name in keys}
        comparisons[role]["strongest_complete_source_teacher"] = contrast(
            point[role] - best_point, boot[role] - best_draw
        )
    paths = (Path(__file__), MATH / "scores.json", CODE / "scores.json",
             MATH / "checkpoints.json", CODE / "checkpoints.json")
    write_json(OUT, {
        "sources": {str(path): sha(path) for path in paths}, "models": models, "comparisons": comparisons,
        "math_n": n_math, "code_n": n_code,
        "scope": "Original independently frozen results. Equal task weights and separate within-task paired "
                 "resampling. Select the strongest single whole source teacher for every draw.",
    })
    print(models, comparisons["candidate"], flush=True)


if __name__ == "__main__":
    main()
