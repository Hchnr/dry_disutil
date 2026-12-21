"""Audit the frozen blind responses and report paired task-specific intervals."""

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import olmo_math_code_middle_transport as run
from scripts.ifeval_run import sha, verify, write_json


def main():
    plan = run.checked()
    score_path = run.REPORT / "scores.json"
    score = run.read(score_path)
    verify(run.PLAN, score["plan_sha256"])
    verify(run.FIT, score["fit_sha256"])
    names = tuple(run.MODELS)
    items = {task: [c["row"]["id"] for c in plan["blind"] if c["row"]["task"] == task]
             for task in ("gsm_diag", "mbpp_diag")}
    arms = {}
    for name in names:
        path = run.raw(name)
        verify(path, score["records"][name])
        arms[name] = run.records(path, run.PLAN, run.manifest(name), "plan_sha256", "checkpoint_sha256")
        if set(arms[name]) != set(items["gsm_diag"] + items["mbpp_diag"]):
            raise ValueError(f"Unexpected paired blind items for {name}")

    outcomes = {
        "raw_math": ("gsm_diag", lambda r: bool(r["correct"])),
        "eos_explicit_math": ("gsm_diag", lambda r: r["finish"] == "eos" and r["explicit_correct"]),
        "executed_code": ("mbpp_diag", lambda r: bool(r["correct"])),
    }
    contrasts = {}
    for metric, (task, outcome) in outcomes.items():
        ids = items[task]
        values = np.asarray([[outcome(row[item]) for item in ids] for row in arms.values()],dtype=float)
        point, sampled = bootstrap({metric:values},10_000,run.SEED)
        p, d = point[metric], sampled[metric]
        pairs = {}
        for idx, name in enumerate(names):
            if name == "repair":
                continue
            pairs[name] = {
                "estimate_pp": float(p[2]-p[idx]),
                "paired_95_pp": np.quantile(d[2]-d[idx], [0.025,0.975]).tolist(),
                "wins": int((values[2]>values[idx]).sum()),
                "losses": int((values[2]<values[idx]).sum()),
                "different_token_sequences": sum(arms["repair"][i]["generated"]!=arms[name][i]["generated"] for i in ids),
            }
        contrasts[metric] = {"counts": dict(zip(names,values.sum(1).astype(int).tolist(),strict=True)),
                             "teachers": {"both":int(((values[0]>0)&(values[1]>0)).sum()),
                                          "code31_only":int((values[0]>values[1]).sum()),
                                          "math31_only":int((values[1]>values[0]).sum())},
                             "repair_minus":pairs}
    result = {"summary_sha256":sha(score_path),"records":score["records"],"metrics":contrasts}
    write_json(run.REPORT / "paired_intervals.json", result)
    print(result,flush=True)


if __name__ == "__main__":
    main()
