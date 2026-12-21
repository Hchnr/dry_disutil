"""Run the original Qwen utility gates on the frozen asymmetric entity."""

import argparse
from pathlib import Path

from score_qwen15b_asymmetric_vocabulary import (
    ARM, ARTIFACT_FILES, REPORT as PREVIOUS, TEACHER, UTILITY, original_utility,
)
from score_qwen15b_ffn_kl_fold import verified
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import hash_weight, read

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save

REPORT = PREVIOUS / "original_utility_supplement"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_asymmetric_utility_supplement")


def freeze(args):
    prior = read(PREVIOUS / "plan.json")
    build = read(PREVIOUS / "construction.json")
    strict = PREVIOUS / "fresh_and_languages"
    decisions = read(strict / "decisions.json")
    plan_hash = sha256(PREVIOUS / "plan.json")
    if (decisions["formal_original_open"] or decisions["fresh_c4_teacher"]
            or decisions["summary_sha256"] != sha256(strict / "summary.csv") or build["plan_sha256"] != plan_hash):
        raise ValueError("The pre-existing strict C4 failure and original physical artifact must remain frozen")
    source = Path(prior["work"]) / ARM
    utility = UTILITY / "general_quality/protocol.json"
    utility_plan = read(utility)
    records = {}
    for task, inputs in utility_plan["datasets"].items():
        receipt = prior["comparison_cache"]["formal"][task][TEACHER]
        teacher_folder = verified(receipt)
        meta, rows = read_run(teacher_folder)
        data = Path(inputs["data"]) / f"{task}.jsonl"
        if (len(rows[task]) != inputs["documents"] or sha256(data) != meta["data"][task]["sha256"]
                or sha256(source / "tokenizer.json") != meta["tokenizer_sha256"]):
            raise ValueError(f"Original official utility input or reference changed: {task}")
        records[task] = {**receipt, "data": str(data), "data_sha256": sha256(data), "documents": len(rows[task])}
    refs = [Path(__file__), PREVIOUS / "plan.json", PREVIOUS / "construction.json",
            strict / "decisions.json", strict / "summary.csv", utility, Path("scripts/score_qwen15b_asymmetric_vocabulary.py"),
            Path("src/drydistill/qwen_vocab_asymmetric.py"), Path("src/drydistill/qwen_vocab_subspace.py"),
            Path("src/drydistill/eval_score.py"), Path("scripts/report_query_quality_gate.py")]
    plan = {"scope": "Supplemental original utility gates on the fixed checkpoint after a strict C4 failure. "
                    "The original decision stays false; no model selection or tuning.",
            "references": {str(path): sha256(path) for path in refs}, "arm": ARM, "checkpoint": str(source),
            "parameters": build["parameters"], "weight_sha256": build["files"][ARM],
            "previous_decisions": decisions, "datasets_and_teacher_raw_references": records,
            "original_utility_gates": utility_plan["gate"], "device": args.device,
            "work": str(args.work), "comparison": "full original teacher only"}
    return prior, build, plan


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    prior, build, plan = freeze(args)
    lock = args.report / "plan.json"
    if lock.is_file() and read(lock) != plan:
        raise ValueError("The supplemental evaluation protocol changed")
    if not lock.is_file():
        save(lock, plan)
    if args.action == "freeze":
        return
    source = Path(plan["checkpoint"])
    check_files(source, plan["weight_sha256"])
    check_files(Path(prior["source"]), prior["source_sha256"])
    install_link(args.work / ARM, source)
    receipt = args.report / "construction.json"
    if receipt.is_file() and read(receipt) != build:
        raise ValueError("The original construction receipt changed")
    if not receipt.is_file():
        save(receipt, build)
    original_utility(args, prior, build)
    check_files(source, {name: plan["weight_sha256"][name] for name in ARTIFACT_FILES})
    quality = args.report / "general_quality"
    outputs = [quality / name for name in ("protocol.json", "quality_gate.csv",
                                            "quality_gate_per_item.csv", "quality_gate_decisions.json")]
    save(args.report / "receipt.json", {"protocol_sha256": sha256(lock),
         "original_construction_sha256": sha256(PREVIOUS / "construction.json"),
         "supplemental_outputs": {str(path): sha256(path) for path in outputs},
         "checkpoint_weights": {name: hash_weight(source / name) for name in ARTIFACT_FILES},
         "strict_admission_still_passed": plan["previous_decisions"]["formal_original_open"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--report", type=Path, default=REPORT)
    run(parser.parse_args())
