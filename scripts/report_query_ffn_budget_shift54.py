"""Audit the 5.4% Q/K split and pair its development results with the frozen 5.6% split."""

import argparse
import json
from pathlib import Path

from report_query_body_fisher import TASK_DATA
from report_query_ffn_robust_budget import audit, checked
from report_query_frontier import audit_checkpoint, relative, save
from report_query_history_confirmation import checked_student
from report_query_output_kl_swaps import checked_result
from safetensors.torch import load_file

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def verify_checksums(path):
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256(name) != digest:
            raise ValueError(f"A frozen file has changed: {name}")


def confirmation_pairs(report, results, reference, candidate, previous):
    frozen = json.loads((report / "freeze.json").read_text())
    rows = []
    for cohort, protocol in frozen["cohorts"].items():
        task = protocol["task"]
        run, prior = results / cohort, reference / cohort
        for name in ("collected.json", f"{task}.jsonl"):
            if sha256(run / "teacher" / name) != sha256(prior / "teacher" / name):
                raise ValueError(f"The teacher record differs from the prior comparison: {cohort}")
        teacher, raw = read_run(run / "teacher")
        current_meta, current = checked_result(run, "historycorrffn2048", task, teacher, raw[task])
        old_meta, old = checked_result(prior, "historycorrffn2048", task, teacher, raw[task])
        checked_student(current_meta, candidate)
        checked_student(old_meta, previous)
        current_ppl, delta, lower, upper = relative(current, old)
        rows.append({"cohort": cohort, "method": "history_cross54", "reference": "history_cross56",
                     "student_ppl": current_ppl, "reference_ppl": current_ppl / (1 + delta / 100),
                     "pct_ppl_change": delta, "lower": lower, "upper": upper})
    save(report / "paired_56.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/query_compact/ffn_robust_budget/shift54"))
    parser.add_argument("--results", type=Path, default=Path("results/query_history_cross_ffn_shift54"))
    parser.add_argument("--reference", type=Path, default=Path("results/query_history_cross_ffn"))
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--confirmation-reference", type=Path, default=Path("results/query_history_confirmation"))
    args = parser.parse_args()
    for manifest in ("preconstruction.sha256", "predevelopment.sha256"):
        verify_checksums(args.results / manifest)
    plan_file = args.report / "plan.json"
    plan = json.loads(plan_file.read_text())
    transfer = plan["cross_transfer"]
    paths = transfer["args"]
    template = Path(paths["template_output"]) / "ffnrobust512"
    candidate = Path(paths["output"]) / "historycorrffn2048"
    reference = Path(transfer["reference_56"])
    physical = audit(Path(plan["anchor"]), template, plan)
    template_calibration = json.loads((template.parent / "calibration.json").read_text())
    if template_calibration["plan_sha256"] != sha256(plan_file):
        raise ValueError("The FFN template used a different frozen plan")
    mapping = json.loads((candidate / "mapping.json").read_text())
    reference_mapping = json.loads((reference / "mapping.json").read_text())
    audit_checkpoint(candidate, mapping, expected_usage=None)
    if (mapping["ffn_widths"] != [11008 - k for k in physical["channels_removed_by_layer"]]
        or mapping["template_mapping_sha256"] != sha256(template / "mapping.json")
        or mapping["net_qk_rows"] != plan["anchor_net_qk_rows"]
        or mapping["short_diagonal_sha256"] != plan["anchor_score_sha256"]
        or mapping["history_covariance_sha256"] != transfer["covariance_sha256"]
        or mapping["correlation_weight"] != transfer["correlation_weight"]
        or mapping["unchanged_non_qk_tensors_verified"] != 227
        or sha256(paths["prior_scores"]) != transfer["prior_scores_sha256"]
        or sha256(reference / "mapping.json") != transfer["reference_56_mapping_sha256"]):
        raise ValueError("The transferred checkpoint differs from its frozen construction")
    physical["preserved_template_non_qk_tensors"] = mapping["unchanged_non_qk_tensors_verified"]
    score_files = [path.parent / "plane_scores.safetensors" for path in (reference, candidate)]
    if [sha256(path) for path in score_files] != [receipt["score_sha256"] for receipt in (reference_mapping, mapping)]:
        raise ValueError("The saved Q/K masks have changed")
    old_cut, new_cut = [load_file(path)["historycorrffn2048"].eq(0) for path in score_files]
    physical["restored_qk_planes"] = int((old_cut & ~new_cut).sum())
    physical["newly_deleted_qk_planes"] = int((new_cut & ~old_cut).sum())
    old_cfg, new_cfg = [json.loads((path / "config.json").read_text()) for path in (reference, candidate)]
    physical["qk_unmasked_support_nested"] = all(
        set(old["keep"]).issubset(new["keep"]) for name in ("compact_query", "compact_key")
        for old, new in zip(old_cfg[name], new_cfg[name], strict=True)
    )
    phase = sha256("src/drydistill/olmo_rope.py")
    development, pairs, uppers = [], [], {}
    for task, data in TASK_DATA.items():
        location = args.results / task
        baseline, raw = read_run(location / "teacher")
        if baseline["data"][task]["sha256"] != sha256(data) or baseline["protocol"]["olmo_layer_rope"] != phase:
            raise ValueError(f"Changed the development protocol: {task}")
        teacher = raw[task]
        controls = {
            "qk_only6": (location, "tailrankfisher512", Path(paths["tail_reference"]) / "tailrankfisher512"),
            "history_cross56": (args.reference / task, "historycorrffn2048", reference),
        }
        runs = {**controls, "history_cross54": (location, "historycorrffn2048", candidate)}
        observations = {}
        for name, (run, alias, expected) in runs.items():
            scores, checkpoint, manifest = checked(run, alias, task, baseline, teacher)
            if checkpoint.resolve() != expected.resolve() or manifest["parameters"] != plan["target_parameters"]:
                raise ValueError(f"Unexpected checkpoint or parameters: {checkpoint}")
            observations[name] = scores
            ppl, delta, low, high = relative(scores, teacher)
            development.append({"task": task, "method": name, "ppl": ppl, "teacher_ppl": ppl / (1 + delta / 100),
                                "delta_ppl_percent": delta, "ci_low_percent": low, "ci_high_percent": high})
            if name == "history_cross54":
                uppers[task] = high
        for name in controls:
            _, delta, low, high = relative(observations["history_cross54"], observations[name])
            pairs.append({"task": task, "model": "history_cross54", "reference": name,
                          "delta_ppl_percent": delta, "ci_low_percent": low, "ci_high_percent": high})
    save(args.report / "development.csv", development)
    save(args.report / "paired.csv", pairs)
    previous = reference_mapping["ffn_widths"]
    previous_tail, new_tail = [load_file(path / "curves.safetensors")["ordered_weak_channels"] for path in (
        Path("/tmp/dry_disutil_20261218/query_ffn_robust_budget_shift56"), template.parent)]
    physical["ffn_channel_deletions_nested"] = bool((new_tail[:, :previous_tail.shape[1]] == previous_tail).all()) and all(
        new <= old for old, new in zip(previous, mapping["ffn_widths"], strict=True)
    )
    before = zip(previous, mapping["ffn_widths"], template_calibration["weight_only_proxy_removed_channels_per_layer"],
                 strict=True)
    save(args.report / "allocation.csv", [{"layer": layer, "width_56": old, "width_54": new,
                                          "weight_prior_proxy_removed_54": prior}
                                         for layer, (old, new, prior) in enumerate(before, 1)])
    dump(args.report / "development_decision.json", {"physical_audit": physical, "model_sha256": mapping["model_sha256"],
         "candidate_path": str(candidate), "candidate_mapping_sha256": sha256(candidate / "mapping.json"),
         "plan_sha256": sha256(plan_file), "development_gate_percent": 2, "candidate_upper_percent": uppers,
         "passes_development": all(up <= 2 for up in uppers.values()), "holdout_used_in_development_decision": False})
    if args.confirmation:
        confirmation_pairs(args.report / "confirmation", args.confirmation, args.confirmation_reference,
                           candidate, reference)


if __name__ == "__main__":
    main()
