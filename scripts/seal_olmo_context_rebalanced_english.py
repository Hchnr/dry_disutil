"""Seal the independent fresh OPUS result and bind the fixed English replications."""

import argparse
import csv
import json
from pathlib import Path

from olmo_bpe_weight_trim import source_plan

from drydistill.single_export import file_hash
from drydistill.single_probe import dump


REPORT = Path("reports/query_compact/olmo3_bpe_visibility")
LONG_TEMPLATE = REPORT / "ascii_rebalanced/extended/plan.json"


def seal(registration):
    trial = source_plan(registration)
    root = registration.parent
    fresh = root / "fresh_opus"
    protocol = source_plan(fresh / "plan.json")
    plan_hash = file_hash(fresh / "plan.json")
    decision = json.loads((fresh / "decision.json").read_text())
    if decision["plan_sha256"] != plan_hash or not decision["fresh_joint_admitted"]:
        raise ValueError("The fresh disjoint OPUS-100 test has not admitted this variant")
    artifacts = {str(fresh / name): file_hash(fresh / name) for name in
                 ("plan.json", "sampling_manifest.json", "decision.json", "summary.csv", "per_document.csv",
                  "teacher.json", "context16384.json", "ascii.json")}
    if any(json.loads((fresh / f"{arm}.json").read_text())["plan_sha256"] != plan_hash
           for arm in ("teacher", "context16384", "ascii")):
        raise ValueError("The fresh three-arm scores were not recorded under one frozen protocol")
    with (fresh / "summary.csv").open() as stream:
        bounds = {row["cohort"]: float(row["upper"]) for row in csv.DictReader(stream)
                  if (row["name"], row["reference"]) == ("ascii", "teacher")}
    if set(bounds) != set(protocol["corpora"]) or max(bounds.values()) > 2:
        raise ValueError("The fresh six-language gate evidence differs from the decision")
    source = Path(trial["output"])
    mapping = json.loads((source / "mapping.json").read_text())
    candidate = protocol["models"]["ascii"]
    if (candidate["path"], candidate["parameters"], mapping["plan_sha256"]) != (
        str(source), trial["expected_student_parameters"], file_hash(registration)
    ) or any(file_hash(source / name) != digest for name, digest in candidate["files"].items()):
        raise ValueError("The fresh-qualified model changed")

    prior = Path(trial["ranking_registration"]).parent
    old_outcome = prior / "original_outcome.json"
    if json.loads(old_outcome.read_text())["jointly_admitted"]:
        raise ValueError("The original contextual mask's frozen disposition changed")
    short_template = prior / "english_holdout/plan.json"
    short = source_plan(short_template)
    long = source_plan(LONG_TEMPLATE)
    prior_scores = prior / "english_holdout/per_document.csv"
    if short["corpora"]["pg19"]["documents"] != 100 or short["corpora"]["c4"]["documents"] != 128:
        raise ValueError("The earlier fixed short English cohorts changed")
    if set(long["cohorts"]) != {"c4_hosts", "pg19_long"}:
        raise ValueError("The previously reserved extended cohorts changed")
    short_dir, long_dir = root / "english_holdout", root / "extended"
    receipt = root / "fresh_outcome.json"
    if any(path.exists() for path in (short_dir, long_dir, receipt)):
        raise ValueError("The fresh outcome or English replications were already sealed")

    evidence = {"local_pass": True, "plan_sha256": plan_hash, "selected": "context_rebalanced",
                "model_sha256": mapping["model_sha256"], "upper_bounds_percent": bounds,
                "older_context_jointly_admitted": False, "older_context_outcome_sha256": file_hash(old_outcome),
                "checksums": artifacts}
    dump(receipt, evidence)
    active = {**artifacts, str(receipt): file_hash(receipt), str(registration): file_hash(registration),
              str(old_outcome): file_hash(old_outcome), str(Path(__file__).resolve()): file_hash(Path(__file__))}
    short.update({"models": {**{arm: short["models"][arm] for arm in ("teacher", "anchor")}, "ascii": candidate},
                  "pairs": [["ascii", role] for role in ("teacher", "anchor", "context16384")],
                  "prerequisite": {"path": str(receipt), "plan_sha256": plan_hash},
                  "scope": "Fixed English short-text replication of the fresh OPUS-qualified rebalanced model."})
    short["cached_scores"]["context16384"] = {"path": str(prior_scores), "name": "ascii"}
    short["checksums"].update({**active, str(short_template): file_hash(short_template),
                               str(prior_scores): file_hash(prior_scores)})
    long.update({"candidate_name": "context_rebalanced", "holdout_decision": str(receipt), "checkpoint": str(source),
                 "weights": {name: candidate["files"][name] for name in long["weights"]}})
    long["checksums"].update({**active, str(LONG_TEMPLATE): file_hash(LONG_TEMPLATE)})
    for directory, plan in ((short_dir, short), (long_dir, long)):
        directory.mkdir()
        outfile = directory / "plan.json"
        dump(outfile, plan)
        print(outfile, file_hash(outfile), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    seal(args.plan)
