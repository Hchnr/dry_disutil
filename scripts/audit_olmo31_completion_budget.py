"""Reconstruct paired completion curves from actual native generation records."""

import argparse
from pathlib import Path

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_late_uniform_formal as formal
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

ROOT = formal.REPORT / "completion_budget"
SPEC = ROOT / "protocol_count_fields.json"
ROLES = formal.MODELS + formal.TEACHERS
FOCUS = ("uniform_donor", "uniform_reciprocal", "trace_reciprocal")
FINISHES = {"gsm8k": ("eos",), "humaneval": ("eos", "stop")}
BUDGETS = (128, 256, 384, 512)
SEED = 2026121994


def freeze():
    if SPEC.is_file():
        plan = formal.read(SPEC)
        for file, mark in plan["sources"].items():
            verify(Path(file), mark)
        return plan
    previous = formal.freeze()
    scores = formal.read(formal.REPORT / "scores.json")
    verify(formal.LOCK, scores["protocol_sha256"])
    config = previous["settings"]["config"]
    caps = {"gsm8k": config["math"]["max_new"], "humaneval": config["human"]["max_new"]}
    plan = {"sources": {str(p): sha(p) for p in (Path(__file__), Path(formal.__file__), formal.LOCK,
                                                 formal.REPORT / "scores.json", Path("src/drydistill/generation_report.py"))},
            "raw_sha256": scores["raw_sha256"], "observed_caps": caps, "grid": list(BUDGETS),
            "generation_count_fields": {r: "tokens" if r in formal.TEACHERS else "total_new" for r in ROLES},
            "finished_reasons": FINISHES, "bootstrap": [10000, SEED],
            "restriction": "Post-hoc analysis of actual generated histories. Credit only a correct native completed "
                           "response observed by the requested token budget. Do not rescore partially generated text or "
                           "claim a shorter-cap rerun or measured request latency. Integrate every integer budget from 1 "
                           "to each task's own original cap; equal-weight the two task means."}
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(SPEC, plan)
    return plan


def measure():
    plan = freeze()
    scored = formal.freeze()
    index, raw, _ = formal.load_results(scored)
    if raw != plan["raw_sha256"]:
        raise ValueError("The full original completion records changed")
    observed = {}
    for task, ids in scored["expected_ids"].items():
        histories = [[index[role][task, i] for i in ids] for role in ROLES]
        cap = plan["observed_caps"][task]
        count = np.array([[r[plan["generation_count_fields"][role]] for r in rows]
                          for role, rows in zip(ROLES, histories, strict=True)])
        if any("generated" in r and len(r["generated"]) != k
               for rows, lengths in zip(histories, count, strict=True) for r, k in zip(rows, lengths, strict=True)):
            raise ValueError("Archived generated token IDs differ from their physical length")
        correct = np.array([[bool(r["correct"]) for r in rows] for rows in histories])
        finish = np.array([[r["finish"] in plan["finished_reasons"][task] for r in rows] for rows in histories])
        if (count < 0).any() or (count > cap).any():
            raise ValueError(f"Unregistered generated length for {task}")
        observed[task] = (count, correct & finish)

    def aggregate(values, compared_to_best=True):
        point, draws = bootstrap(values, *plan["bootstrap"])
        teachers = [ROLES.index(role) for role in formal.TEACHERS]
        result = {}
        for metric, scores in point.items():
            refs = draws[metric]
            comparisons = {}
            for role in FOCUS:
                i = ROLES.index(role)
                others = [k for k in FOCUS if k != role]
                comparisons[role] = {r: paired(scores[i] - scores[j], refs[i] - refs[j])
                                     for r in others for j in (ROLES.index(r),)}
                if compared_to_best:
                    comparisons[role]["strongest_teacher"] = paired(scores[i] - scores[teachers].max(),
                                                                    refs[i] - refs[teachers].max(axis=0))
            result[metric] = {"point": dict(zip(ROLES, map(float, scores), strict=True)), "paired": comparisons}
        return result

    curves = {}
    for budget in plan["grid"]:
        curves[str(budget)] = aggregate({task: correct & (count <= budget) for task, (count, correct) in observed.items()})
    area = aggregate({task: correct * np.maximum(cap + 1 - np.maximum(count, 1), 0) / cap
                      for task, (count, correct) in observed.items() for cap in (plan["observed_caps"][task],)})
    tokens = aggregate({task: count / 100 for task, (count, _) in observed.items()}, compared_to_best=False)
    proof = {"protocol_sha256": sha(SPEC), "observed_cap": plan["observed_caps"], "counts_by_budget": curves,
             "area_under_completion_curve_pct": area, "generated_tokens": {t: tokens[t] for t in observed}}
    write_json(ROOT / "results.json", proof)
    for task in (*observed, "specialty"):
        print(task, area[task], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "measure"))
    args = parser.parse_args()
    (freeze if args.action == "freeze" else measure)()
