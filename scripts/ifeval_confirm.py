"""Freeze diagnostic selection before exposing any IFEval holdout responses."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from scripts.ifeval_run import (
    DIRECT_CONFIG,
    REPORTS,
    checkpoint,
    dataset_split,
    merged_checkpoint,
    report,
    run,
    sha,
    verify,
    write_json,
    write_table,
)

RULE = Path("configs/ifeval_fusion_selection.json")
LOCK = REPORTS / "ifeval_confirm_lock.json"
OUT = Path("results/ifeval_holdout")
PATHS = {
    "code-if-mean": Path("artifacts/ifeval_fusion/code-if/mean"),
    "code-if-select": Path("/tmp/dry_disutil_20261218/ifeval_selective/code-if-select"),
}
DONORS = ("olmo-code", "olmo-if")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def freeze(rule, cfg):
    if LOCK.exists():
        raise FileExistsError(f"confirmation already frozen at {LOCK}")
    score_path = REPORTS / "ifeval_fusion_macro.csv"
    diag_path = REPORTS / "ifeval_fusion_diagnostic.csv"
    score = {r["model"]: r for r in table(score_path)}
    detail = {(r["task"], r["model"]): r for r in table(diag_path)}
    criteria = rule["selection"]
    if not {*criteria["controls"], criteria["candidate"]}.issubset(score):
        raise ValueError("the candidate and both diagnostic controls must be sealed")
    # Verify the task-specialization evidence under the already frozen diagnostic.
    for task, model, ref in (("ifeval_direct", "olmo-if", "olmo-code"), ("gsm_diag", "olmo-code", "olmo-if")):
        if float(detail[task, model][f"vs_{ref}_95_low_pp"]) <= 0:
            raise ValueError(f"donor specialization was not established on {task}")
    candidate = score[criteria["candidate"]]
    advance = (
        min(float(candidate["vs_mean_95_low_pp"]), float(candidate["vs_shuffled_columns_95_low_pp"])) > 0
    )
    selected = criteria["candidate"] if advance else "code-if-mean"
    path, model = merged_checkpoint(PATHS[selected], cfg["tokenizer"]["sha256"])
    write_json(
        LOCK,
        {
            "selection_rule_sha256": sha(RULE),
            "score_sha256": sha(score_path),
            "task_diagnostic_sha256": sha(diag_path),
            "diagnostic_column_gain_intervals_low_pp": {
                "vs_mean": float(candidate["vs_mean_95_low_pp"]),
                "vs_shuffled_columns": float(candidate["vs_shuffled_columns_95_low_pp"]),
            },
            "advanced_column_candidate": advance,
            "selected": selected,
            "artifact_path": str(path),
            "selected_manifest_sha256": model["manifest_sha256"],
            "donor_manifests": {
                name: checkpoint(name, cfg["teachers"][name])[1]["manifest_sha256"] for name in DONORS
            },
        },
    )
    print(selected, model["manifest_sha256"])


def verify_choice():
    lock = json.loads(LOCK.read_text())
    verify(RULE, lock["selection_rule_sha256"])
    verify(REPORTS / "ifeval_fusion_macro.csv", lock["score_sha256"])
    verify(REPORTS / "ifeval_fusion_diagnostic.csv", lock["task_diagnostic_sha256"])
    return lock


def report_instruction_types(models):
    by_type = []
    for name in models:
        folder = OUT / name
        done = json.loads((folder / "done.json").read_text())
        records = folder / "rows.jsonl"
        verify(records, done["sha256"])
        counts, strict, loose = Counter(), Counter(), Counter()
        for line in records.read_text().splitlines():
            row = json.loads(line)
            for category, s, l in zip(
                row["instruction_ids"], row["strict_instructions"], row["loose_instructions"], strict=True
            ):
                counts[category] += 1
                strict[category] += s
                loose[category] += l
        by_type.extend(
            {
                "model": name,
                "instruction_type": category,
                "items": count,
                "strict_correct": strict[category],
                "loose_correct": loose[category],
            }
            for category, count in sorted(counts.items())
        )
    write_table(REPORTS / "ifeval_holdout_by_instruction.csv", by_type)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("models", nargs="*")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    rule = json.loads(RULE.read_text())
    verify("configs/generation.json", rule["original_F"]["generation_sha256"])
    verify("configs/eval.json", rule["original_F"]["general_eval_sha256"])
    protocol = rule["new_instruction_dimension"]
    verify(DIRECT_CONFIG, protocol["protocol_sha256"])
    split_path = REPORTS / "ifeval_diag_split.json"
    verify(split_path, protocol["split_sha256"])
    cfg = json.loads(DIRECT_CONFIG.read_text())
    if args.action == "freeze":
        if args.models:
            parser.error("selection is determined by the frozen rule")
        freeze(rule, cfg)
        return
    lock = verify_choice()
    final = lock["selected"]
    verify(Path(lock["artifact_path"]) / "fusion.json", lock["selected_manifest_sha256"])
    models = [*DONORS, final]
    _, split = dataset_split(cfg["dataset"])
    if len(split["holdout"]) != protocol["prompts"]:
        raise ValueError("unexpected IFEval holdout size")
    if args.action == "report":
        for name in models:
            if not (OUT / name / "done.json").is_file():
                raise FileNotFoundError(f"complete held-out generation before reporting: {name}")
        report(split, models, DIRECT_CONFIG, OUT, OUT.name, cohort="holdout")
        report_instruction_types(models)
        return
    if not args.models or set(args.models) - set(models):
        parser.error("run accepts only the frozen donors and selected checkpoint")
    raw = [json.loads(line) for line in Path(cfg["dataset"]["path"]).read_text().splitlines()]
    by_key = {row["key"]: row for row in raw}
    rows = [by_key[key] for key in split["holdout"]]
    for name in args.models:
        artifact = Path(lock["artifact_path"]) if name == final else None
        if artifact is None:
            _, identity = checkpoint(name, cfg["teachers"][name])
            if identity["manifest_sha256"] != lock["donor_manifests"][name]:
                raise ValueError(f"donor manifest changed for {name}")
        run(name, args.device, rows, split, cfg, DIRECT_CONFIG, OUT, artifact=artifact, cohort="holdout")


if __name__ == "__main__":
    main()
