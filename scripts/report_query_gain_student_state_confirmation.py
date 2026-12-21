"""Freeze the admitted deployment-state fit and pair it directly with the earlier dense-state fit."""

import argparse
import json
from pathlib import Path

from report_query_frontier import relative, save
from report_query_gain_confirmation import ALIAS, references
from report_query_gain_confirmation import freeze as freeze_original
from report_query_gain_confirmation import report as report_original
from report_query_output_kl_swaps import checked_result

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run


def freeze(args):
    freeze_original(args)
    frozen = json.loads((args.output / "freeze.json").read_text())
    dense_path = Path("reports/query_compact/gain_residual_fit/holdout/freeze.json")
    dense = json.loads(dense_path.read_text())
    for field in ("cohorts", "teacher", "anchor", "supplement", "primary_rule"):
        if dense[field] != frozen[field]:
            raise ValueError(f"A fixed procedural field differs from the dense-state evaluation: {field}")
    paths = {str(dense_path): sha256(dense_path), str(args.output / "freeze.json"): sha256(args.output / "freeze.json")}
    dense_candidate = Path(dense["candidate"])
    for name in ("config.json", "mapping.json", "tokenizer.json"):
        file = str(dense_candidate / name)
        paths[file] = sha256(file)
        if paths[file] != dense["sha256"][file]:
            raise ValueError("The earlier dense-state checkpoint metadata changed")
    for label, spec in frozen["cohorts"].items():
        ref, _ = references(label)
        task = spec["task"]
        teacher, records = read_run(ref / "teacher")
        meta, _ = checked_result(args.dense_scored / label, ALIAS, task, teacher, records[task])
        if (Path(meta["checkpoint"]).resolve() != dense_candidate.resolve()
            or meta["source_hashes"]["mapping.json"] != paths[str(dense_candidate / "mapping.json")]):
            raise ValueError("The archived dense-state result has a different checkpoint")
        for file in ("collected.json", f"{task}.jsonl"):
            score = args.dense_scored / label / ALIAS / file
            paths[str(score)] = sha256(score)
    with (args.output / "comparison_freeze.json").open("x", encoding="utf-8") as handle:
        json.dump({"prior_dense_candidate": str(dense_candidate), "prior_dense_model_sha256": dense["model_sha256"],
                   "primary_ucb_percent": 2.0, "bootstrap_repeats": 10000, "seed": 20261218,
                   "dense_results": str(args.dense_scored), "sha256": paths}, handle, indent=2)
        handle.write('\n')


def report(args):
    extra = json.loads((args.output / "comparison_freeze.json").read_text())
    for file, expected in extra["sha256"].items():
        if sha256(file) != expected:
            raise ValueError(f"The paired-comparison receipt changed: {file}")
    if Path(extra["dense_results"]).resolve() != args.dense_scored.resolve():
        raise ValueError("Use the original frozen dense-state scoring directory")
    report_original(args)
    paths = json.loads((args.output / "freeze.json").read_text())
    pairs, documents = [], []
    for label, spec in paths["cohorts"].items():
        ref, _ = references(label)
        task = spec["task"]
        teacher, records = read_run(ref / "teacher")
        _, new = checked_result(args.holdout / label, ALIAS, task, teacher, records[task])
        _, old = checked_result(args.dense_scored / label, ALIAS, task, teacher, records[task])
        ppl, delta, lower, upper = relative(new, old)
        pairs.append({"cohort": label, "ppl": ppl, "dense_state_ppl": ppl / (1 + delta / 100),
                      "relative_percent": delta, "lower": lower, "upper": upper, "documents": len(new)})
        for candidate, prior in zip(new, old, strict=True):
            documents.append({"cohort": label, "document": candidate["id"], "tokens": candidate["tokens"],
                              "student_state_nll": candidate["nll"], "dense_state_nll": prior["nll"]})
    save(args.output / "paired_dense_state.csv", pairs)
    save(args.output / "dense_per_document.csv", documents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/gain_residual_student_state/holdout"))
    parser.add_argument("--development", type=Path, default=Path("results/query_gain_residual_student_state"))
    parser.add_argument("--holdout", type=Path, default=Path("results/query_gain_residual_student_state_holdout"))
    parser.add_argument("--dense-scored", type=Path, default=Path("results/query_gain_residual_holdout"))
    args = parser.parse_args()
    {"freeze": freeze, "report": report}[args.action](args)
