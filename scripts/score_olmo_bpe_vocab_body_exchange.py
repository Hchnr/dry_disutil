"""Apply paired raw-byte gates to the exact vocabulary/body exchange controls."""

import argparse
from pathlib import Path

from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import compare, source_plan
from report_olmo_bpe_joint import scores
from report_query_frontier import save
from score_olmo_wmt_bpe import evaluate

from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ROOT = Path("reports/query_compact/olmo3_bpe_vocab_body_exchange")
PREVIOUS = Path("reports/query_compact/olmo3_bpe_context_envelope")
WIKI = Path("data/wiki40b_body_exchange_test/manifest.json")
STAGES = ("development", "wiki40b")


def write_lock(path, contents):
    if path.exists():
        if read_json(path) != contents:
            raise ValueError("The original paired score plan was already frozen")
    else:
        dump(path, contents)


def register(folder, sha, parameters):
    keys = ("config.json", "generation_config.json", "mapping.json", "merge_graph.json", "visibility.json")
    receipt = read_json(folder / "mapping.json")
    if receipt["model_sha256"] != sha or receipt["parameters"] != parameters:
        raise ValueError("Unexpected candidate weight fingerprint or physical budget")
    return {"path": str(folder), "files": {name: file_hash(folder / name) for name in keys} | {"model.safetensors": sha},
            "parameters": parameters, "encoding": "visibility", "reindexed": True}


def freeze():
    construction_path = ROOT / "plan.json"
    receipt_path = ROOT / "construction.json"
    original = read_json(construction_path)
    receipt = read_json(receipt_path)
    fingerprint = file_hash(construction_path)
    if receipt["plan_sha256"] != fingerprint:
        raise ValueError("The physical export used a different construction plan")
    candidates = {name: register(Path(original[name]), receipt[name + "_model_sha256"], receipt["parameters"])
                  for name in ("direct", "folded")}
    for item in candidates.values():
        if read_json(Path(item["path"]) / "mapping.json")["plan_sha256"] != fingerprint:
            raise ValueError("The scored candidate used a different construction plan")
    for name in ("config.json", "merge_graph.json", "visibility.json"):
        if candidates["direct"]["files"][name] != candidates["folded"]["files"][name]:
            raise ValueError("Unequal tokenizer or topology in the fold comparison")
    planned = {}
    for stage in ("development", "opus_validation"):
        source = PREVIOUS / stage / "plan.json"
        planned[stage] = (source, source_plan(source))
    pg_path, pg = planned["development"]
    opus_path, opus = planned["opus_validation"]
    common = {k: pg[k] for k in ("context", "tokens_per_batch")}
    if any(opus[k] != v for k, v in common.items()) or pg["models"]["teacher"] != opus["models"]["teacher"]:
        raise ValueError("Different dense model or text protocols across frozen cohorts")
    prior_pg = PREVIOUS / "development/per_document.csv"
    prior_opus = PREVIOUS / "opus_validation/per_document.csv"
    teacher_pg = Path(pg["cached_scores"]["teacher"]["path"])
    reference = {"pg19": {"teacher": [str(teacher_pg), "teacher"], "prior": [str(prior_pg), "ascii"]},
                 "c4": {"teacher": [str(teacher_pg), "teacher"], "prior": [str(prior_pg), "ascii"]}}
    reference.update({tag: {"teacher": [str(prior_opus), "teacher"], "prior": [str(prior_opus), "ascii"]}
                      for tag in opus["corpora"]})
    files = [pg_path, opus_path, prior_pg, prior_opus, teacher_pg, construction_path, receipt_path,
             Path(__file__), Path("scripts/score_olmo_wmt_bpe.py")]
    corpora = pg["corpora"] | opus["corpora"]
    files.extend(Path(x["path"]) for x in corpora.values())
    plan = common | {"corpora": corpora, "models": {"teacher": pg["models"]["teacher"], **candidates},
                     "cached": reference, "max_bpb_upper": 2.0,
                     "selection": "Among arms passing all eight development upper bounds, take lowest maximum bound."
                                  " Prefer direct on an exact tie. No new design after opening Wiki-40B.",
                     "checksums": {str(p): file_hash(p) for p in files}}
    out = ROOT / "development"
    write_lock(out / "plan.json", plan)
    parent_hash = file_hash(out / "plan.json")
    for name, reference in (("english", pg), ("opus", opus)):
        subplan = common | {"models": plan["models"], "byte_limit": reference["byte_limit"],
                            "corpora": reference["corpora"], "parent_sha256": parent_hash,
                            "checksums": plan["checksums"]}
        write_lock(out / name / "plan.json", subplan)


def freeze_wiki():
    dev = ROOT / "development/plan.json"
    decision_path = ROOT / "development/decision.json"
    decision = read_json(decision_path)
    plan = source_plan(dev)
    selected = decision["selected"]
    if selected not in ("direct", "folded") or decision["plan_sha256"] != file_hash(dev):
        raise ValueError("No predeclared exchange qualified for Wiki-40B")
    manifest = read_json(WIKI)
    if manifest["split"] != "test" or len(manifest["cohorts"]) != 6:
        raise ValueError("The independent Wiki-40B test inventory changed")
    old = source_plan(PREVIOUS / "opus_validation/plan.json")["models"]["ascii"]
    refs = {"teacher": plan["models"]["teacher"], "prior": old, "selected": plan["models"][selected]}
    checks = {str(path): file_hash(path) for path in (dev, decision_path, WIKI, Path(__file__),
                                                     Path("scripts/score_olmo_wmt_bpe.py"))}
    corpora = {}
    for name, spec in manifest["cohorts"].items():
        checks[spec["path"]] = spec["sha256"]
        corpora[name] = {"path": spec["path"], "documents": spec["documents"]}
    write_lock(ROOT / "wiki40b/plan.json", {"models": refs, "byte_limit": manifest["byte_limit"], "context": 4096,
               "tokens_per_batch": plan["tokens_per_batch"], "corpora": corpora, "max_bpb_upper": 2.0,
               "checksums": checks, "selected_development_arm": selected})


def report(path, stage):
    plan = source_plan(path)
    if stage == "development":
        names = ("direct", "folded")
        pairs = (("direct", "teacher"), ("folded", "teacher"), ("direct", "prior"),
                 ("folded", "prior"), ("folded", "direct"))
        qualify = names
    else:
        names = ("teacher", "prior", "selected")
        pairs = (("prior", "teacher"), ("selected", "teacher"), ("selected", "prior"))
        qualify = ("selected",)
    parts = (path.parent / "english/plan.json", path.parent / "opus/plan.json") if stage == "development" else (path,)
    runs = {name: {"corpora": {}} for name in names}
    for part in parts:
        if stage == "development" and read_json(part)["parent_sha256"] != file_hash(path):
            raise ValueError("A development byte limit was not bound to the same combined protocol")
        for name in names:
            run = read_json(part.parent / f"{name}.json")
            if run["plan_sha256"] != file_hash(part):
                raise ValueError("A result does not use the paired frozen plan")
            runs[name]["corpora"].update(run["corpora"])
    summary, documents, read_cache = [], [], {}
    for cohort in plan["corpora"]:
        values = {name: run["corpora"][cohort] for name, run in runs.items()}
        for name, (filename, key) in plan.get("cached", {}).get(cohort, {}).items():
            if filename not in read_cache:
                read_cache[filename] = scores(Path(filename))
            values[name] = read_cache[filename][key, cohort]
        for name, rows in values.items():
            documents.extend({"cohort": cohort, "name": name, **row} for row in rows)
        for name, ref in pairs:
            bpb, change, low, upper = compare(values[name], values[ref])
            summary.append({"cohort": cohort, "name": name, "reference": ref, "bpb": bpb,
                            "change_percent": change, "lower": low, "upper": upper})
            print(cohort, name, ref, change, low, upper, flush=True)
    save(path.parent / "summary.csv", summary)
    save(path.parent / "per_document.csv", documents)
    bounds = {name: max(row["upper"] for row in summary if row["name"] == name and row["reference"] == "teacher")
              for name in qualify}
    winner = min(bounds, key=lambda name: (bounds[name], name))
    selected = winner if bounds[winner] <= plan["max_bpb_upper"] else None
    dump(path.parent / "decision.json", {"plan_sha256": file_hash(path), "selected": selected,
                                        "upper95_worst_language_percent": bounds})
    print("Qualified:", selected, bounds, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--stage", choices=STAGES, default="development")
    parser.add_argument("--arm")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    args.plan = ROOT / args.stage / "plan.json"
    if args.action == "freeze":
        freeze() if args.stage == "development" else freeze_wiki()
    elif args.action == "run" and args.arm:
        if args.stage == "development":
            parent = args.plan
            for subset in ("english", "opus"):
                args.plan = parent.parent / subset / "plan.json"
                part = source_plan(args.plan)
                if part["parent_sha256"] != file_hash(parent):
                    raise ValueError("Development subset was not sealed under the same decision rule")
                evaluate(args, part)
        else:
            evaluate(args, source_plan(args.plan))
    elif args.action == "report":
        report(args.plan, args.stage)
    else:
        parser.error("run requires --arm")
