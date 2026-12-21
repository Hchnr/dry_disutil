"""Replicate the fixed context-risk checkpoint on archived aligned WMT24++ texts."""

import argparse
import csv
import json
from pathlib import Path

from olmo_bpe_weight_trim import compare, source_plan
from report_query_frontier import save as save_table
from score_olmo_wmt_bpe import evaluate

from drydistill.single_export import file_hash
from drydistill.single_probe import dump


ORIGINAL = Path("reports/query_compact/olmo3_bpe_wmt24pp")


def seal_original(registration, candidate_sha):
    stages = {}
    for name in ("development", "english_holdout", "opus100"):
        root = registration.parent / name
        measured = json.loads((root / "plan.json").read_text())
        decision = json.loads((root / "decision.json").read_text())
        if (decision["plan_sha256"] != file_hash(root / "plan.json")
                or measured["models"]["ascii"]["files"]["model.safetensors"] != candidate_sha):
            raise ValueError("The archived original gate is not for the registered candidate")
        with (root / "summary.csv").open() as stream:
            rows = [{"cohort": row["cohort"], "upper": float(row["upper"])} for row in csv.DictReader(stream)
                    if row["name"] == "ascii" and row["reference"] == "teacher"]
        stages[name] = {
            "local_pass": decision["local_pass"], "teacher_upper_bounds": rows,
            "checksums": {str(root / file): file_hash(root / file)
                          for file in ("plan.json", "decision.json", "summary.csv", "ascii.json")},
        }
    if tuple(stages[stage]["local_pass"] for stage in stages) != (True, True, False):
        raise ValueError("Expected the immutable English pass and OPUS multilingual near miss")
    if (registration.parent / "extended").exists() or (registration.parent / "global_mmlu").exists():
        raise ValueError("The original gate must not have opened its supplementary cohorts")
    out = registration.parent / "original_outcome.json"
    evidence = {"model_sha256": candidate_sha, "construction_plan_sha256": file_hash(registration),
                "jointly_admitted": False, "reserved_cohorts_opened": False, "stages": stages}
    if out.exists():
        if json.loads(out.read_text()) != evidence:
            raise ValueError("The sealed original outcome changed")
    else:
        dump(out, evidence)
    return out


def freeze(registration):
    trial = source_plan(registration)
    folder = Path(trial["output"])
    checkpoint = json.loads((folder / "mapping.json").read_text())
    if checkpoint["plan_sha256"] != file_hash(registration) or checkpoint["parameters"] != trial["expected_student_parameters"]:
        raise ValueError("Replication requires the original unmodified candidate")
    close_original = seal_original(registration, checkpoint["model_sha256"])
    out = registration.parent / "wmt24pp_replication"
    if out.exists():
        raise ValueError("The independent replication is already sealed")
    original = ORIGINAL / "plan.json"
    wmt = source_plan(original)
    references = {role: ORIGINAL / f"{role}.json" for role in ("teacher", "anchor")}
    if any(json.loads(path.read_text())["plan_sha256"] != file_hash(original) for path in references.values()):
        raise ValueError("The WMT control scores use a different evaluation protocol")
    previous = json.loads((registration.parent / "opus100" / "plan.json").read_text())
    candidate = previous["models"]["ascii"]
    if any(file_hash(folder / name) != digest for name, digest in candidate["files"].items()):
        raise ValueError("The model or visible vocabulary changed between OPUS and replication")
    wmt["models"] = {**{role: wmt["models"][role] for role in references}, "ascii": candidate}
    wmt["archived_reference_scores"] = {role: str(path) for role, path in references.items()}
    wmt["pairs"] = [["anchor", "teacher"], ["ascii", "anchor"], ["ascii", "teacher"]]
    wmt["scope"] = "Independent six-locale WMT24++ robustness replication of the frozen context-risk candidate. It cannot revise the original failed OPUS gate or open the reserved long and Global-MMLU cohorts."
    wmt["original_outcome"] = str(close_original)
    files = (original, registration, close_original, *references.values(), Path(__file__).resolve())
    wmt["checksums"].update({str(path): file_hash(path) for path in files})
    out.mkdir()
    dump(out / "plan.json", wmt)
    print(out / "plan.json", file_hash(out / "plan.json"), flush=True)


def summarize(plan_path, plan):
    run = json.loads((plan_path.parent / "ascii.json").read_text())
    if run["plan_sha256"] != file_hash(plan_path):
        raise ValueError("The replicated candidate score does not match the frozen WMT plan")
    cohorts = {"ascii": run["corpora"], **{
        role: json.loads(Path(path).read_text())["corpora"] for role, path in plan["archived_reference_scores"].items()
    }}
    rows, documents = [], []
    for cohort in plan["corpora"]:
        for name, reference in plan["pairs"]:
            measured, baseline = cohorts[name][cohort], cohorts[reference][cohort]
            bpb, value, low, high = compare(measured, baseline)
            row = {"cohort": cohort, "name": name, "reference": reference, "documents": len(measured),
                   "bits_per_byte": bpb, "change_percent": value, "lower": low, "upper": high,
                   "tokens": sum(r["tokens"] for r in measured), "reference_tokens": sum(r["tokens"] for r in baseline),
                   "changed_from_original": sum(r["changed"] for r in measured)}
            rows.append(row)
            print(cohort, name, reference, value, low, high, flush=True)
        documents.extend({"cohort": cohort, "name": name, **row}
                         for name, groups in cohorts.items() for row in groups[cohort])
    save_table(plan_path.parent / "summary.csv", rows)
    save_table(plan_path.parent / "per_document.csv", documents)
    dump(plan_path.parent / "replication_status.json", {
        "plan_sha256": file_hash(plan_path), "original_joint_gate_pass": False, "reserved_opened": False,
        "all_wmt_dense_uppers_at_most_2pct": all(row["upper"] <= 2 for row in rows
                                               if (row["name"], row["reference"]) == ("ascii", "teacher")),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", "summarize"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2",))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.plan)
    elif args.action == "score":
        args.arm = "ascii"
        evaluate(args, source_plan(args.plan))
    else:
        summarize(args.plan, source_plan(args.plan))
