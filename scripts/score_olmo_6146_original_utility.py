"""Reuse the original quality gate for either fixed 6.146% refit."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import eval_olmo_vocab_joint_refit as joint
import eval_olmo_vocab_qk_gram as gram
import score_olmo_vocab_tail_attention_original as scorer

from drydistill.eval_report import read_run
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab

VARIANTS = {"joint_refit": joint, "gram_refit": gram}


def freeze(role, variant):
    output = variant.ROOT / "original_utility"
    results = variant.WORK / "original_utility"
    original, proof = joint.read(scorer.BASE), joint.read(variant.RECEIPT)
    decision = joint.read(variant.ROOT / "decision.json")
    for record in (proof, decision):
        joint.verify(variant.LOCK, record["plan_sha256"])
    model = variant.OUT
    files = {}
    for name, mark in proof["sha256"].items():
        joint.verify(model / name, mark)
        files[name] = {"path": str(model / name), "sha256": mark}
    references = (
        Path(__file__), Path(scorer.__file__), scorer.BASE, variant.LOCK, variant.RECEIPT, variant.ROOT / "decision.json",
        Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py"),
    )
    records = {}
    for task in scorer.TASKS:
        source = scorer.PRIOR_RESULTS / task / "teacher"
        meta, data = read_run(source)
        if (meta["alias"] != "teacher" or meta["tokenizer_sha256"] != files["tokenizer.json"]["sha256"]
                or len(data[task]) != original["datasets"][task]["documents"]):
            raise ValueError("The archived teacher does not match the original comparison")
        records[task] = {str(source / name): joint.digest(source / name) for name in ("collected.json", f"{task}.jsonl")}
        link = results / task / "teacher"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(source.resolve(), target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError("Invalid original teacher link")
    output.mkdir(parents=True, exist_ok=True)
    joint.seal(output / "protocol.json", {
        **original, "model_paths": {"teacher": original["model_paths"]["teacher"], role: str(model)},
        "frozen_files": {"teacher": original["frozen_files"]["teacher"], role: files},
        "teacher": records, "pins": {str(path): joint.digest(path) for path in references},
        "purpose": "Prospectively fixed original-utility evaluation with frozen parameters. The independent strict-text "
                   "decision is recorded separately and never replaced by this gate.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate", "report"))
    parser.add_argument("--role", required=True, choices=VARIANTS)
    parser.add_argument("--tasks", nargs="+", choices=scorer.TASKS, default=scorer.TASKS)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    variant = VARIANTS[args.role]
    if args.action == "freeze":
        freeze(args.role, variant)
    else:
        output, results = variant.ROOT / "original_utility", variant.WORK / "original_utility"
        with patch.multiple(scorer, ROLE=args.role, TARGET=variant.OUT, OUT=output, RESULTS=results,
                            load_vocab_tail=load_paired_parent_vocab):
            if args.action == "evaluate":
                scorer.evaluate(args.tasks, args.device)
            else:
                scorer.locked()
                scorer.report_gate(SimpleNamespace(protocol=output / "protocol.json", output=output, results=results))
