"""Measure original project utility on the fixed two-parent checkpoint."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import score_olmo_vocab_tail_attention_original as scorer
from eval_olmo_vocab_paired_parent import LOCK, RECEIPT, ROOT, WORK
from eval_olmo_vocab_paired_parent import OUT as TARGET
from eval_olmo_vocab_tail_radius import digest, read, seal, verify

from drydistill.eval_report import read_run
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab

OUT = ROOT / "original_utility"
RESULTS = WORK / "original_utility"
ROLE = "paired_parent_rank384"


def freeze():
    receipt, strict = read(RECEIPT), read(ROOT / "decision.json")
    if strict["strict_pass"]:
        raise ValueError("This independent diagnostic records the previously failed strict gate")
    for event in (receipt, strict):
        verify(LOCK, event["plan_sha256"])
    original = read(scorer.BASE)
    candidate = {}
    for name, mark in receipt["sha256"].items():
        verify(TARGET / name, mark)
        candidate[name] = {"path": str(TARGET / name), "sha256": mark}
    mark = original["frozen_files"]["teacher"]["tokenizer.json"]["sha256"]
    verify(TARGET / "tokenizer.json", mark)
    candidate["tokenizer.json"] = {"path": str(TARGET / "tokenizer.json"), "sha256": mark}
    records = {}
    for task in scorer.TASKS:
        source = scorer.PRIOR_RESULTS / task / "teacher"
        meta, data = read_run(source)
        if (
            meta["alias"] != "teacher" or meta["tokenizer_sha256"] != mark
            or len(data[task]) != original["datasets"][task]["documents"]
        ):
            raise ValueError("The archived original project teacher changed")
        records[task] = {str(source / f): digest(source / f) for f in ("collected.json", f"{task}.jsonl")}
        link = RESULTS / task / "teacher"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(source.resolve(), target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError("Incorrect archived teacher link")
    inputs = (
        scorer.BASE, Path(scorer.__file__), Path(__file__), LOCK, RECEIPT, ROOT / "decision.json",
        Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_rope.py"),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    return seal(OUT / "protocol.json", {
        **original, "model_paths": {"teacher": original["model_paths"]["teacher"], ROLE: str(TARGET)},
        "frozen_files": {"teacher": original["frozen_files"]["teacher"], ROLE: candidate},
        "pins": {str(p): digest(p) for p in inputs}, "teacher": records,
        "purpose": "Separate original-project diagnostic of one fixed 384-rank two-parent artifact, whose independent "
                   "strict language modeling gate did not pass. Candidate tensors and previous decisions stay frozen.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--tasks", nargs="+", choices=scorer.TASKS, default=scorer.TASKS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        with patch.multiple(
            scorer, ROLE=ROLE, TARGET=TARGET, OUT=OUT, RESULTS=RESULTS, load_vocab_tail=load_paired_parent_vocab
        ):
            if args.action == "run":
                scorer.evaluate(args.tasks, args.device)
            else:
                scorer.locked()
                scorer.report_gate(SimpleNamespace(protocol=OUT / "protocol.json", output=OUT, results=RESULTS))
