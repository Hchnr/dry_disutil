"""Confirm one fixed OLMo 2 bounded-axis checkpoint using the original native holdout runner."""

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import score_olmo2_plane_holdout as original
from report_query_frontier import relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run


def freeze(args):
    original.PROTOCOL = Path("reports/query_compact/olmo2_gain_product/holdout/freeze.json")
    old = json.loads(original.PROTOCOL.read_text())
    study = json.loads((args.report.parent / "plan.json").read_text())
    dev = json.loads((args.report.parent / "development_decision.json").read_text())
    candidate = Path(study["candidate"])
    official = json.loads((Path(old["teacher"]) / "source.json").read_text())
    if (not dev["passes_development"] or dev["mapping_sha256"] != sha256(candidate / "mapping.json")
        or old["paired_ratio_upper"] != 1.02):
        raise ValueError("The immutable candidate did not qualify under the original gate")
    modes = {"product_rank16": old["modes"]["product_rank16"], candidate.name: {
        name: sha256(candidate / name) for name in ("mapping.json", "config.json", "tokenizer.json")}}
    checkpoints = candidate.parent
    candidate_weights = {name: json.loads((checkpoints / name / "mapping.json").read_text())["model_sha256"]
                         for name in modes}
    if candidate_weights[candidate.name] != dev["model_sha256"]:
        raise ValueError("Changed the scored candidate weights")
    baseline_records = {}
    for key, spec in old["cohorts"].items():
        for model in ("teacher", "product_rank16"):
            record = args.baseline / key / model
            baseline_records[f"{key}/{model}"] = {name: sha256(record / name)
                                                     for name in ("collected.json", f"{spec['task']}.jsonl")}
    code = {**old["code_sha256"], str(Path(__file__).resolve().relative_to(Path.cwd().resolve())): sha256(__file__),
            str(original.PROTOCOL): sha256(original.PROTOCOL),
            "scripts/score_olmo2_plane_holdout.py": sha256("scripts/score_olmo2_plane_holdout.py")}
    plan = {**old, "reference_protocol_sha256": sha256(original.PROTOCOL), "modes": modes,
            "runtime": {**old["runtime"], "device": args.device}, "code_sha256": code,
            "selection": "One immutable bounded-axis candidate and the fixed product-rank16 comparison",
            "candidate_weights_sha256": candidate_weights, "checkpoints": str(checkpoints),
            "teacher_shards_sha256": {entry["path"]: entry["lfs"]["oid"] for entry in official["entries"]
                                      if entry["path"].endswith(".safetensors")},
            "baseline": str(args.baseline), "baseline_records": baseline_records,
            "development": study["results"], "development_decision_sha256": sha256(args.report.parent / "development_decision.json")}
    original.check_files(Path("."), code)
    admitted, receipts = original.read_development(Path(plan["development"]), plan)
    if set(admitted) != set(modes):
        raise ValueError("The single frozen candidate and its fixed comparison must qualify in both development domains")
    plan["development_receipts"] = receipts
    args.report.mkdir(parents=True, exist_ok=True)
    with (args.report / "freeze.json").open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
        handle.write("\n")


def evaluate(args):
    original.PROTOCOL = args.report / "freeze.json"
    plan = json.loads(original.PROTOCOL.read_text())
    original.check_files(Path("."), plan["code_sha256"])
    original.check_files(Path(plan["teacher"]), plan["teacher_hashes"])
    checkpoints = Path(plan["checkpoints"])
    for name, hashes in plan["modes"].items():
        original.check_files(checkpoints / name, hashes)
    admitted, receipts = original.read_development(Path(plan["development"]), plan)
    if set(admitted) != set(plan["modes"]) or receipts != plan["development_receipts"]:
        raise ValueError("A development receipt changed after holdout freeze")
    for label, spec in plan["cohorts"].items():
        original.check_files(Path(spec["data"]), {"manifest.json": spec["manifest_sha256"],
                                                  f"{spec['task']}.jsonl": spec["corpus_sha256"]})
        for model in ("teacher", "product_rank16"):
            folder = args.output / label / model
            if not folder.exists():
                shutil.copytree(Path(plan["baseline"]) / label / model, folder)
            original.check_files(folder, plan["baseline_records"][f"{label}/{model}"])
    original.evaluate(SimpleNamespace(development=Path(plan["development"]), checkpoints=checkpoints,
                                       output=args.output), plan)
    pairs, documents = [], []
    for label, spec in plan["cohorts"].items():
        task = spec["task"]
        data = {alias: read_run(args.output / label / alias)[1][task] for alias in ("teacher", *plan["modes"])}
        target = data["bounded_axes"]
        for alias, rows in data.items():
            documents.extend({"cohort": label, "model": alias, **row} for row in rows)
            if alias == "bounded_axes":
                continue
            if [(s["id"], s["tokens"]) for s in rows] != [(s["id"], s["tokens"]) for s in target]:
                raise ValueError("The comparison must score the same documents and positions")
            ppl, delta, low, high = relative(target, rows)
            pairs.append({"cohort": label, "reference": alias, "documents": len(rows), "tokens": sum(r["tokens"] for r in rows),
                          "candidate_ppl": ppl, "reference_ppl": ppl / (1 + delta / 100), "ppl_change_percent": delta,
                          "ci_low_percent": low, "ci_high_percent": high})
    save(args.report / "paired.csv", pairs)
    save(args.report / "per_document.csv", documents)
    shutil.copyfile(args.output / "decision.json", args.report / "decision.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--report", type=Path, default=Path("reports/query_compact/olmo2_bounded_axes/holdout"))
    parser.add_argument("--baseline", type=Path, default=Path("results/olmo2_gain_product_holdout"))
    parser.add_argument("--output", type=Path, default=Path("results/olmo2_bounded_axes_holdout"))
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate}[args.action](args)
