"""Test the admitted middle-gate checkpoints with the existing native decoder."""

import fcntl
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts import eval_olmo31_attention_terminal_transport as native
from scripts import olmo31_midgate_adjoint as fit
from scripts.ifeval_run import sha, verify, write_json

EVALUATION = fit.REPORT / "evaluation_protocol.json"


def main():
    plan, rules = fit.freeze()
    physical = fit.REPORT / "physical_gate.json"
    if not physical.exists() or not fit.read(physical)["passes"]:
        print("The frozen physical gate did not authorize external decoding", flush=True)
        return
    verify(fit.LOCK, fit.read(physical)["protocol_sha256"])
    parents = ("code31", "math31", fit.prior.FIXED)
    pins = (Path(__file__), Path(native.__file__), physical, fit.LOCK, fit.prior.external.LOCK,
            *(fit.REPORT / f"{r}.json" for r in fit.ROLES),
            *(native.REF.WORK / f"{r}_{d}.json" for d in ("math", "code") for r in parents))
    receipt = {"pins": {str(p): sha(p) for p in pins}, "screen_ids": rules["screen_ids"],
               "statistics": "Strict MATH accuracy with real EOS and APPS execution. Paired equal-macro exact source cohorts."}
    if EVALUATION.exists() and fit.read(EVALUATION) != receipt:
        raise ValueError("A prior evaluation uses a different release protocol")
    if not EVALUATION.exists():
        write_json(EVALUATION, receipt)
    native.EVAL_LOCK = EVALUATION
    native.design = SimpleNamespace(REPORT=fit.REPORT, WORK=fit.WORK, LOCK=fit.LOCK, GPU=fit.prior.GPU)
    geometry = {"primary_ids": rules["screen_ids"], "parameter_count": plan["parameters"]}
    with fit.prior.LEASE.open("r+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(fit.prior.GPU)
        torch.set_num_threads(4)
        for role in fit.ROLES:
            native.evaluate(plan, geometry, role, full=False)
    rng = np.random.default_rng(plan["bootstrap"]["seed"])
    roles = (*parents, *fit.ROLES)
    counts, macros, per_task_boot = {}, {r: [] for r in roles}, {r: [] for r in roles}
    for domain, ids in rules["screen_ids"].items():
        draws = rng.integers(len(ids), size=(plan["bootstrap"]["rounds"], len(ids)))
        rows = {r: native.REF.evidence(plan, r, domain) for r in parents}
        for r in fit.ROLES:
            scored = fit.read(fit.WORK / f"prefix_{r}_{domain}.json")
            verify(EVALUATION, scored["evaluation_protocol_sha256"])
            rows[r] = fit.prior.case_map(scored["rows"])
        stats = {r: np.array([x[i]["correct"] and (domain == "code" or x[i]["finish"] == "eos") for i in ids])
                 for r, x in rows.items()}
        counts[domain] = {r: int(a.sum()) for r, a in stats.items()}
        for r, a in stats.items():
            macros[r].append(float(100 * a.mean()))
            per_task_boot[r].append(100 * a[draws].mean(axis=1))
    means, boot = {r: float(np.mean(m)) for r, m in macros.items()}, {r: np.mean(b, axis=0) for r, b in per_task_boot.items()}
    means["best_teacher"] = max(means[r] for r in parents[:2])
    boot["best_teacher"] = np.maximum.reduce([boot[r] for r in parents[:2]])
    pairs = {r: {"pp": means[fit.ROLES[0]] - means[r], "ci95_pp": np.quantile(boot[fit.ROLES[0]] - boot[r], (.025, .975)).tolist()}
             for r in (parents[-1], fit.ROLES[1], "best_teacher")}
    result = {"protocol_sha256": sha(EVALUATION), "counts": counts, "equal_macro_percent": means, "adjoint_paired": pairs}
    write_json(fit.REPORT / "external_screen.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
