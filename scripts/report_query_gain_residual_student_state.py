"""Audit deployment-state fit scores and pair them with the dense-state fit on development only."""

import argparse
import json
from pathlib import Path

from report_query_body_fisher import TASK_DATA
from report_query_ffn_robust_budget import checked
from report_query_frontier import relative, save
from report_query_gain_residual_fit import summarize, verify
from report_query_projected_plane_gram import ALIAS
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def main(args):
    plan = json.loads(args.plan.read_text())
    candidate = Path(plan["artifact"]) / ALIAS
    dense_plan_path = Path("reports/query_compact/gain_residual_fit/plan.json")
    if sha256(dense_plan_path) != plan["frozen_dense_state_plan_sha256"]:
        raise ValueError("The prior fit protocol changed")
    dense = Path(json.loads(dense_plan_path.read_text())["artifact"]) / ALIAS
    artifact = verify(args)
    if artifact["teacher_forwards"] != 0 or artifact["student_full_forwards"] != 4:
        raise ValueError("The candidate did not use the frozen student-state calibration procedure")
    summarize(args, artifact, label="deployment_gain_fit")
    pairs = []
    for task in TASK_DATA:
        baseline, original = read_run(args.reference / task / "teacher")
        new, new_path, _ = checked(args.development / task, ALIAS, task, baseline, original[task])
        old, old_path, _ = checked(args.dense_reference / task, ALIAS, task, baseline, original[task])
        if new_path.resolve() != candidate.resolve() or old_path.resolve() != dense.resolve():
            raise ValueError(f"Unexpected repaired checkpoints in {task}")
        ppl, delta, lower, upper = relative(new, old)
        pairs.append({"task": task, "ppl": ppl, "reference_ppl": ppl / (1 + delta / 100),
                      "percent": delta, "low": lower, "high": upper})
    save(args.plan.parent / "paired_dense_state.csv", pairs)
    with safe_open(candidate / "model.safetensors", framework="pt", device="cpu") as a, safe_open(
        dense / "model.safetensors", framework="pt", device="cpu"
    ) as b:
        distinct, nonzero = 0, 0
        for layer in range(32):
            key = f"model.layers.{layer}.self_attn.q_norm.weight"
            left, right = a.get_tensor(key), b.get_tensor(key)
            if not (left.eq(0) == right.eq(0)).all():
                raise ValueError("The two corrections changed the original Q-norm support")
            distinct += int(left.ne(right).sum())
            nonzero += int(left.ne(0).sum())
    dump(args.plan.parent / "paired_dense_state_gains.json", {"active_q_gain_coordinates": nonzero,
         "bf16_values_differing_between_fits": distinct, "dense_mapping_sha256": sha256(dense / "mapping.json"),
         "student_mapping_sha256": sha256(candidate / "mapping.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/gain_residual_student_state/plan.json"))
    parser.add_argument("--development", type=Path, default=Path("results/query_gain_residual_student_state"))
    parser.add_argument("--reference", type=Path, default=Path("results/query_history_cross_ffn_shift54"))
    parser.add_argument("--dense-reference", type=Path, default=Path("results/query_gain_residual_fit"))
    main(parser.parse_args())
