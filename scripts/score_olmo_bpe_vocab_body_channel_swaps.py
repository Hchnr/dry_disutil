"""Evaluate the single same-width channel-exchange candidate on frozen cohorts."""

import argparse
from pathlib import Path

from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import compare, source_plan
from report_olmo_bpe_joint import scores
from report_query_frontier import save
from score_olmo_bpe_vocab_body_exchange import WIKI, register, write_lock
from score_olmo_wmt_bpe import evaluate

from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ROOT = Path("reports/query_compact/olmo3_bpe_vocab_body_channel_swaps")
PRIOR = ROOT.parent / "olmo3_bpe_vocab_body_exchange/development"
ARMS = ("swapped", "teacher", "prior")


def freeze():
    construction = ROOT / "plan.json"
    actual = ROOT / "construction.json"
    plan = source_plan(construction)
    receipt = read_json(actual)
    if receipt["plan_sha256"] != file_hash(construction):
        raise ValueError("The measured export is not the registered intervention")
    candidate = register(Path(plan["output"]), receipt["folded_model_sha256"], receipt["parameters"])
    old = source_plan(PRIOR / "plan.json")
    for field in ("config.json", "merge_graph.json", "visibility.json"):
        if candidate["files"][field] != old["models"]["folded"]["files"][field]:
            raise ValueError("The swap changed the physical configuration or tokenizer")
    files = (construction, actual, PRIOR / "plan.json", PRIOR / "per_document.csv", Path(__file__),
             Path("scripts/score_olmo_wmt_bpe.py"))
    checks = {str(file): file_hash(file) for file in files}
    root = ROOT / "development"
    protocol = {"models": {"swapped": candidate, "teacher": old["models"]["teacher"]}, "corpora": old["corpora"],
                "max_upper_percent": 2, "checksums": checks,
                "reference_rows": str(PRIOR / "per_document.csv")}
    write_lock(root / "plan.json", protocol)
    parent = file_hash(root / "plan.json")
    for subset in ("english", "opus"):
        old_sub = PRIOR / subset / "plan.json"
        meta = source_plan(old_sub)
        scoped = {key: meta[key] for key in ("corpora", "context", "byte_limit", "tokens_per_batch")}
        scoped.update(models=protocol["models"], checksums=checks | {str(old_sub): file_hash(old_sub)} | meta["checksums"],
                      parent_plan_sha256=parent)
        write_lock(root / subset / "plan.json", scoped)


def freeze_wiki():
    dev = ROOT / "development/plan.json"
    receipt = ROOT / "development/decision.json"
    old = read_json(receipt)
    plan = source_plan(dev)
    if not old["qualified"] or old["plan_sha256"] != file_hash(dev):
        raise ValueError("All eight prespecified development bounds must pass")
    evidence = read_json(WIKI)
    earlier = source_plan(PRIOR / "plan.json")
    broad = ROOT.parent / "olmo3_bpe_context_envelope/opus_validation/plan.json"
    prior = source_plan(broad)["models"]["ascii"]
    modes = {"teacher": earlier["models"]["teacher"], "prior": prior, "swapped": plan["models"]["swapped"]}
    pins = {str(path): file_hash(path) for path in (dev, receipt, WIKI, broad, Path(__file__),
                                                    Path("scripts/score_olmo_wmt_bpe.py"))}
    corpora = {}
    for name, spec in evidence["cohorts"].items():
        pins[spec["path"]] = spec["sha256"]
        corpora[name] = {key: spec[key] for key in ("path", "documents")}
    write_lock(ROOT / "wiki40b/plan.json", {"models": modes, "corpora": corpora, "context": 4096,
              "tokens_per_batch": 8192, "byte_limit": evidence["byte_limit"], "checksums": pins})


def score(args):
    path = args.plan
    if args.stage == "development":
        if args.arm != "swapped":
            raise ValueError("The development comparators are already frozen")
        for subset in ("english", "opus"):
            args.plan = path.parent / subset / "plan.json"
            plan = source_plan(args.plan)
            if plan["parent_plan_sha256"] != file_hash(path):
                raise ValueError("An original byte range changed")
            if not (args.plan.parent / "swapped.json").exists():
                evaluate(args, plan)
    else:
        evaluate(args, source_plan(path))


def report(path, stage):
    plan = source_plan(path)
    if stage == "development":
        values = scores(Path(plan["reference_rows"]))
        for subset in ("english", "opus"):
            local = path.parent / subset
            run = read_json(local / "swapped.json")
            if run["plan_sha256"] != file_hash(local / "plan.json"):
                raise ValueError("Unpaired candidate evaluation")
            values.update({("swapped", name): items for name, items in run["corpora"].items()})
        comparisons = (("swapped", "teacher"), ("swapped", "folded"), ("swapped", "prior"))
    else:
        values = {}
        for name in ARMS:
            run = read_json(path.parent / f"{name}.json")
            if run["plan_sha256"] != file_hash(path):
                raise ValueError("Unpaired Wiki-40B raw-byte evaluation")
            values.update({(name, corpus): items for corpus, items in run["corpora"].items()})
        comparisons = (("swapped", "teacher"), ("swapped", "prior"), ("prior", "teacher"))
    summary = []
    for corpus in plan["corpora"]:
        for name, ref in comparisons:
            bpb, change, lower, upper = compare(values[name, corpus], values[ref, corpus])
            summary.append({"cohort": corpus, "name": name, "reference": ref, "bpb": bpb,
                            "change_percent": change, "lower": lower, "upper": upper})
            print(corpus, name, ref, change, lower, upper, flush=True)
    save(path.parent / "summary.csv", summary)
    save(path.parent / "per_document.csv", [{"cohort": corpus, "name": name, **row}
         for (name, corpus), items in values.items() for row in items])
    bounds = {r["cohort"]: r["upper"] for r in summary if r["reference"] == "teacher" and r["name"] == "swapped"}
    dump(path.parent / "decision.json", {"plan_sha256": file_hash(path), "qualified": max(bounds.values()) <= 2,
                                        "upper95_percent": bounds})
    print(max(bounds.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--stage", choices=("development", "wiki40b"), default="development")
    parser.add_argument("--arm", choices=ARMS, default="swapped")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    args.plan = ROOT / args.stage / "plan.json"
    if args.action == "freeze":
        freeze() if args.stage == "development" else freeze_wiki()
    elif args.action == "run":
        score(args)
    else:
        report(args.plan, args.stage)
