"""Run the matched raw-text control for the frozen head-transport experiment."""

import argparse
import json
from pathlib import Path

from olmo_bpe_weight_trim import compare, source_plan
from report_olmo_bpe_joint import scores
from report_query_frontier import save
from score_olmo_wmt_bpe import evaluate

from drydistill.single_export import file_hash
from drydistill.single_probe import dump

SOURCE = Path("reports/query_compact/olmo3_bpe_head_transport/plan.json")
TEMPLATE = Path("reports/query_compact/olmo3_bpe_visibility/ascii_development/plan.json")
PARENT_SCORES = Path("reports/query_compact/olmo3_bpe_visibility/context_rebalanced/development/per_document.csv")
ARMS = ("direct", "folded")


def read_json(path):
    return json.loads(path.read_text())


def seal(output):
    construction = source_plan(SOURCE)
    template = source_plan(TEMPLATE)
    receipt = read_json(SOURCE.parent / "construction.json")
    cases = {"teacher": template["models"]["teacher"]}
    for name in ARMS:
        folder = Path(construction[name])
        mapping = read_json(folder / "mapping.json")
        actual = file_hash(folder / "model.safetensors")
        expected = receipt["direct_model_sha256"] if name == "direct" else receipt["folded"]["model_sha256"]
        if mapping["model_sha256"] != actual or expected != actual or mapping["plan_sha256"] != file_hash(SOURCE):
            raise ValueError(f"The scored entity differs from the construction: {name}")
        cases[name] = {"path": str(folder), "encoding": "visibility", "reindexed": True,
                       "parameters": construction["parameters"],
                       "files": {key: file_hash(folder / key) for key in (
                           "config.json", "mapping.json", "visibility.json", "merge_graph.json"
                       )} | {"model.safetensors": actual}}
    for file in ("config.json", "visibility.json", "merge_graph.json"):
        if cases["direct"]["files"][file] != cases["folded"]["files"][file]:
            raise ValueError(f"The context fit changed the fixed mask or encoding: {file}")
    dense_scores = Path(template["cached_scores"]["teacher"]["path"])
    result = {key: template[key] for key in ("corpora", "byte_limit", "context", "tokens_per_batch")}
    pins = [SOURCE, TEMPLATE, Path(__file__), Path("scripts/score_olmo_wmt_bpe.py"), dense_scores, PARENT_SCORES,
            *(Path(value["path"]) for value in template["corpora"].values())]
    result.update(models=cases, teacher_cache=str(dense_scores), parent_cache=str(PARENT_SCORES),
                  independent_admission={"direct": "both dense-relative upper bounds <= +2%",
                                         "folded": "both dense-relative upper bounds <= +2% and both matched upper bounds <= 0%"},
                  checksums={str(path): file_hash(path) for path in pins})
    if output.exists() and read_json(output) != result:
        raise ValueError("The original scoring protocol is already locked")
    if not output.exists():
        dump(output, result)


def report(path, plan):
    out = path.parent
    loaded = {name: read_json(out / f"{name}.json") for name in ARMS}
    if any(result["plan_sha256"] != file_hash(path) for result in loaded.values()):
        raise ValueError("The evaluations came from another protocol")
    dense = scores(Path(plan["teacher_cache"]))
    parent = scores(Path(plan["parent_cache"]))
    summary, items = [], []
    pairs = (("direct", "teacher"), ("folded", "teacher"), ("folded", "direct"),
             ("direct", "prior6937"), ("folded", "prior6937"))
    for cohort in plan["corpora"]:
        arms = {name: result["corpora"][cohort] for name, result in loaded.items()}
        arms.update(teacher=dense["teacher", cohort], prior6937=parent["ascii", cohort])
        for name, rows in arms.items():
            items.extend({"cohort": cohort, "name": name, **row} for row in rows)
        for name, reference in pairs:
            bpb, delta, lower, upper = compare(arms[name], arms[reference])
            summary.append({"cohort": cohort, "name": name, "reference": reference, "bpb": bpb,
                            "change_percent": delta, "lower": lower, "upper": upper})
    save(out / "summary.csv", summary)
    save(out / "per_document.csv", items)
    absolute = all(r["upper"] <= 2 for r in summary if r["name"] == "folded" and r["reference"] == "teacher")
    added = all(r["upper"] <= 0 for r in summary if r["name"] == "folded" and r["reference"] == "direct")
    direct_absolute = all(r["upper"] <= 2 for r in summary if r["name"] == "direct" and r["reference"] == "teacher")
    dump(out / "decision.json", {"plan_sha256": file_hash(path), "folded_absolute": absolute,
                                 "folded_vs_matched_control": added, "pass": absolute and added,
                                 "direct_absolute": direct_absolute})
    for row in summary:
        print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "run", "report"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    args.plan = SOURCE.parent / "development/plan.json"
    if args.action == "seal":
        seal(args.plan)
    elif args.action == "run" and args.arm:
        evaluate(args, source_plan(args.plan))
    elif args.action == "report":
        report(args.plan, source_plan(args.plan))
    else:
        parser.error("run requires --arm")
