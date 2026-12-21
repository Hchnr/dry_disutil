"""Compare the admitted FFN writeback to both teachers on independent native math."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import audit_olmo31_rational_branch_scout as scout
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import run_olmo31_math_margin_dense_suffix as dense
from scripts.ifeval_run import sha, verify, write_json

REPORT = dense.REPORT / "independent"
WORK = dense.WORK / "independent"
LOCK = REPORT / "protocol.json"
ROLES = ("fixed_masked", "code", "math31", "transport", "control")
read = trial.previous.read


def freeze():
    plan, native = dense.freeze(), scout.checked()
    if LOCK.exists():
        manifest = read(LOCK)
        for filename, digest in manifest["files"].items():
            verify(Path(filename), digest)
        return manifest
    if plan["heldout_protocol_sha256"] != sha(scout.LOCK):
        raise ValueError("Held-out math assignment changed")
    sources = Path(__file__), Path(scout.__file__), dense.LOCK, scout.LOCK
    manifest = {"files": {str(path): sha(path) for path in sources}, "n": len(native["cases"]),
                "metric": "Same native rational and author last-box scoring and actual EOS. Score each "
                          "original teacher, anchor, transport and sham. Reselect the strongest teacher in "
                          "each paired resample. Math-only evidence does not qualify multi-domain fusion."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, manifest)
    return manifest


def suite(with_candidates):
    freeze()
    p = scout.checked()
    code = trial.spec(trial.checked(), "code")
    models = p["models"] | {"code": code}
    if with_candidates:
        fit_lock = dense.REPORT / "fit_protocol.json"
        evaluation = read(dense.REPORT / "shadow.json")
        verify(fit_lock, evaluation["protocol_sha256"])
        verify(dense.REPORT / "checkpoints.json", evaluation["export_sha256"])
        if not evaluation["passed"]:
            raise ValueError("No native shadow-admitted math artifact")
        checkpoints = read(dense.REPORT / "checkpoints.json")
        verify(fit_lock, checkpoints["protocol_sha256"])
        verify(dense.REPORT / "fit.json", checkpoints["fit_sha256"])
        models |= checkpoints["models"]
    for role in ("code", "transport", "control"):
        if role in models:
            verify(Path(models[role]["path"]) / "tokenizer.json",
                   sha(Path(models["fixed_masked"]["path"]) / "tokenizer.json"))
    return p | {"models": models}


def run(role, device):
    p = suite(role != "code")
    with patch.multiple(scout, LOCK=LOCK, WORK=WORK, DEVICE=device, checked=lambda: p):
        scout.run(role)


def summary():
    p = suite(True)
    rows = dict(scout.baselines(scout.checked()))
    ids = [row["id"] for row in p["cases"]]
    fingerprints = {role: sha(scout.WORK / f"{role}.json") for role in rows}
    for role in ("code", "transport", "control"):
        path = WORK / f"{role}.json"
        data = read(path)
        verify(LOCK, data["protocol_sha256"])
        if data["role"] != role or data["model"] != p["models"][role]:
            raise ValueError("Wrong generated variant on the shared evaluation cohort")
        rows[role] = {row["id"]: row for row in data["rows"]}
        fingerprints[role] = sha(path)
    if any(set(values) != set(ids) for values in rows.values()):
        raise ValueError("Missing native evaluation queries")
    result = {"protocol_sha256": sha(LOCK), "raw_sha256": fingerprints, "n": len(ids), "metrics": {}}
    for metric in ("exact", "strict", "author_exact", "author_strict"):
        arr = np.array([[rows[role][key][metric] for key in ids] for role in ROLES], dtype=float)
        _, draws = bootstrap({"measures": arr}, 10_000, 20261219)
        data = draws["measures"]
        c, m, t = (ROLES.index(role) for role in ("code", "math31", "transport"))
        best = max(arr[c].mean(), arr[m].mean())
        result["metrics"][metric] = {
            "passes": dict(zip(ROLES, arr.sum(1).astype(int).tolist(), strict=True)),
            "transport_vs_strongest_teacher_pp": float(100 * (arr[t].mean() - best)),
            "strongest_teacher_ci95_pp": np.quantile(data[t] - np.maximum(data[c], data[m]), [0.025, 0.975]).tolist(),
            "transport_vs_fusion_ci95_pp": np.quantile(data[t] - data[0], [0.025, 0.975]).tolist(),
        }
    write_json(REPORT / "scores.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    stage = p.add_subparsers(dest="stage", required=True)
    stage.add_parser("freeze")
    runner = stage.add_parser("run")
    runner.add_argument("role", choices=("code", "transport", "control"))
    runner.add_argument("device")
    stage.add_parser("score")
    args = p.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        run(args.role, args.device)
    else:
        summary()
