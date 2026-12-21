"""Score the frozen EOS-based cascade from already recorded teacher trajectories."""

from collections import Counter

import numpy as np

from drydistill.generation_report import bootstrap
from scripts.audit_math500_teacher_complementarity import LOCK, REP, REPORT, SEED
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


def report():
    registration = REPORT / "routing_plan.json"
    scores_file = REPORT / "scores.json"
    plan, scores = map(read_json, (registration, scores_file))
    verify(LOCK, plan["main_plan_sha256"])
    verify(LOCK, scores["plan_sha256"])
    results = {"plan_sha256": sha(registration), "teacher_scores_sha256": sha(scores_file), "budgets": {}}
    for budget in plan["budgets"]:
        pair = scores["per_question"][str(budget)]
        code, math = pair["code31"], pair["math31"]
        if code.keys() != math.keys():
            raise ValueError("Teacher question sets differ")
        accepted, costs, baseline, routed = [], [], [], []
        for item_id, first in code.items():
            second = math[item_id]
            first_ready = first["eos"] and first["explicit_answer"] is not None
            second_ready = second["eos"] and second["explicit_answer"] is not None
            accept = "code" if first_ready else "math" if second_ready else "abstain"
            accepted.append(accept)
            baseline.append(first["eos_explicit_correct"])
            routed.append(first["eos_explicit_correct"] if first_ready else second["eos_explicit_correct"])
            costs.append(first["tokens"] + (0 if first_ready else second["tokens"]))
        points, draws = bootstrap({"accuracy": np.asarray([baseline, routed], dtype=np.float64)}, REP, SEED)
        counts = Counter(accepted)
        cost_ref = sum(x["tokens"] for x in code.values())
        results["budgets"][str(budget)] = {"n": len(accepted), "fallback_calls": len(accepted) - counts["code"],
            "chosen_code": counts["code"], "chosen_math": counts["math"], "abstentions": counts["abstain"],
            "code_only_correct": sum(baseline), "cascade_correct": sum(routed),
            "paired_gain_pp": float(points["accuracy"][1] - points["accuracy"][0]),
            "paired_gain_95_pp": np.quantile(draws["accuracy"][1] - draws["accuracy"][0], [.025, .975]).tolist(),
            "code_only_emitted_tokens": cost_ref, "cascade_archived_emitted_tokens": sum(costs),
            "cascade_token_ratio": sum(costs) / cost_ref}
    write_json(REPORT / "routing_scores.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    report()
