"""Confirm the single OLMo 2 FFN candidate with the existing native paired scorer."""

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import score_olmo2_plane_holdout as original
from report_query_frontier import save
from score_olmo2_ffn_gaussian_fold import comparison

from drydistill.eval_data import sha256


def freeze(args, study, receipt):
    old_path = Path(study["holdout_protocol_source"])
    plan = json.loads(old_path.read_text())
    development = args.plan.parent / "development_decision.json"
    outcome = json.loads(development.read_text())
    base, model, teacher = (Path(study[key]) for key in ("base", "candidate", "teacher"))
    if (not outcome["passes_development"] or study["paired_ratio_upper"] != plan["paired_ratio_upper"]
        or outcome["mapping_sha256"] != sha256(model / "mapping.json")
        or plan["bootstrap"] != study["bootstrap"]):
        raise ValueError("The immutable candidate did not enter under the frozen development gate")
    models = (base, model)
    weights = {item.name: json.loads((item / "mapping.json").read_text())["model_sha256"] for item in models}
    if weights[model.name] != outcome["model_sha256"] or weights[base.name] != plan["candidate_weights_sha256"][base.name]:
        raise ValueError("Changed native score controls or candidate")
    baseline = Path(study["matched_results"] + "_holdout")
    record_hashes = {}
    for cohort, source in plan["cohorts"].items():
        for alias in ("teacher", base.name):
            folder = baseline / cohort / alias
            record_hashes[f"{cohort}/{alias}"] = {
                name: sha256(folder / name) for name in ("collected.json", f"{source['task']}.jsonl")
            }
    workflow = [Path(__file__).resolve().relative_to(Path.cwd()), old_path, args.plan, development,
                args.plan.parent / "predevelopment.json", Path("scripts/score_olmo2_ffn_gaussian_fold.py")]
    plan.update({
        "selection": "One immutable FFN Gaussian-fold checkpoint paired to the fixed bounded_axes baseline",
        "modes": {item.name: {name: sha256(item / name) for name in ("mapping.json", "config.json", "tokenizer.json")}
                  for item in models},
        "candidate_weights_sha256": weights,
        "checkpoints": str(model.parent), "baseline": str(baseline), "baseline_records": record_hashes,
        "development": study["results"], "development_decision_sha256": sha256(development),
        "runtime": {**plan["runtime"], "device": args.device},
        "code_sha256": {**plan["code_sha256"], **{str(file): sha256(file) for file in workflow}},
    })
    original.check_files(Path("."), plan["code_sha256"])
    original.check_files(teacher, plan["teacher_hashes"])
    admitted, verified = original.read_development(Path(plan["development"]), plan)
    if set(admitted) != set(plan["modes"]):
        raise ValueError("The scorer did not admit the two fixed checkpoints")
    plan["development_receipts"] = verified
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)
        file.write("\n")


def run(args, study, receipt):
    original.PROTOCOL = receipt
    plan = json.loads(receipt.read_text())
    source, output = Path(plan["checkpoints"]), Path(study["results"] + "_holdout")
    base, model = (Path(study[key]).name for key in ("base", "candidate"))
    original.check_files(Path("."), plan["code_sha256"])
    original.check_files(Path(plan["teacher"]), plan["teacher_hashes"])
    if set(plan["modes"]) != {base, model}:
        raise ValueError("Unexpected confirmation cohort")
    for name, hashes in plan["modes"].items():
        original.check_files(source / name, hashes)
    admitted, verified = original.read_development(Path(plan["development"]), plan)
    if set(admitted) != {base, model} or verified != plan["development_receipts"]:
        raise ValueError("Changed admissions or development scores")
    for cohort, spec in plan["cohorts"].items():
        original.check_files(Path(spec["data"]), {"manifest.json": spec["manifest_sha256"],
                                                  f"{spec['task']}.jsonl": spec["corpus_sha256"]})
        for alias in ("teacher", base):
            folder = output / cohort / alias
            if not folder.exists():
                shutil.copytree(Path(plan["baseline"]) / cohort / alias, folder)
            original.check_files(folder, plan["baseline_records"][f"{cohort}/{alias}"])
    original.evaluate(SimpleNamespace(development=Path(plan["development"]), checkpoints=source, output=output), plan)
    scores, paired, documents = [], [], []
    for cohort, spec in plan["cohorts"].items():
        summary, row = comparison(output / cohort, spec["task"], ("teacher", base, model), documents)
        scores.extend(summary)
        paired.append(row)
    for name, rows in (("summary.csv", scores), ("paired.csv", paired), ("per_document.csv", documents)):
        save(receipt.parent / name, rows)
    for name in ("decision.json", "admission.json"):
        shutil.copyfile(output / name, receipt.parent / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("step", choices=("freeze", "score"))
    args = parser.parse_args()
    study = json.loads(args.plan.read_text())
    receipt = args.plan.parent / "holdout/freeze.json"
    (freeze if args.step == "freeze" else run)(args, study, receipt)
