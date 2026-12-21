"""Original utility on the fixed exact-parent vocabulary artifact."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import score_olmo_vocab_tail_attention_original as scorer
from eval_olmo_vocab_tail_parent import EXTRA, LOCK, ROOT, TARGET, WORK
from eval_olmo_vocab_tail_radius import digest, read, seal, verify

from drydistill.eval_report import read_run
from drydistill.olmo_vocab_parent import load_parent_vocab

OUT = ROOT / "original_utility"
RESULTS = WORK / "original_utility"
ROLE = "input_parent_residual"


def freeze():
    original = read(scorer.BASE)
    result = read(ROOT / "decision.json")
    receipt = read(ROOT / "parent.json")
    if result["strict_pass"]:
        raise ValueError("The registered supplement refers to the preserved strict failure")
    for row in (result, receipt):
        verify(LOCK, row["plan_sha256"])
    for path, key in (
        ("model.safetensors", "main_sha256"),
        (EXTRA, "aux_sha256"),
        ("mapping.json", "mapping_sha256"),
    ):
        verify(TARGET / path, receipt[key])
    verify(TARGET / "tokenizer.json", original["frozen_files"]["teacher"]["tokenizer.json"]["sha256"])
    target = {
        k: {"path": str(TARGET / k), "sha256": digest(TARGET / k)}
        for k in ("model.safetensors", EXTRA, "mapping.json", "config.json", "tokenizer.json")
    }
    cached = {}
    for task in scorer.TASKS:
        previous = scorer.PRIOR_RESULTS / task / "teacher"
        meta, rows = read_run(previous)
        if (
            meta["alias"] != "teacher"
            or meta["tokenizer_sha256"] != target["tokenizer.json"]["sha256"]
            or len(rows[task]) != original["datasets"][task]["documents"]
        ):
            raise ValueError("The archived reference changed")
        cached[task] = {
            str(previous / key): digest(previous / key) for key in ("collected.json", f"{task}.jsonl")
        }
        folder = RESULTS / task / "teacher"
        folder.parent.mkdir(parents=True, exist_ok=True)
        if not folder.exists():
            folder.symlink_to(previous.resolve(), target_is_directory=True)
        if folder.resolve() != previous.resolve():
            raise ValueError("Unexpected teacher link")
    pins = [
        scorer.BASE,
        Path(scorer.__file__),
        Path(__file__),
        LOCK,
        ROOT / "decision.json",
        ROOT / "parent.json",
        Path("src/drydistill/olmo_vocab_parent.py"),
        Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_rope.py"),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    return seal(
        OUT / "protocol.json",
        {
            **original,
            "model_paths": {"teacher": original["model_paths"]["teacher"], ROLE: str(TARGET)},
            "frozen_files": {"teacher": original["frozen_files"]["teacher"], ROLE: target},
            "purpose": "Original utility gate for the single already-locked parent-residual artifact. "
            "No candidate choice and no revision to the independent strict result.",
            "pins": {str(p): digest(p) for p in pins},
            "teacher": cached,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run", "report"))
    p.add_argument("--tasks", nargs="+", choices=scorer.TASKS, default=scorer.TASKS)
    p.add_argument("--device", default="cuda:4")
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        with patch.multiple(
            scorer, ROLE=ROLE, TARGET=TARGET, OUT=OUT, RESULTS=RESULTS, load_vocab_tail=load_parent_vocab
        ):
            if args.action == "run":
                scorer.evaluate(args.tasks, args.device)
            else:
                scorer.locked()
                scorer.report_gate(
                    SimpleNamespace(protocol=OUT / "protocol.json", output=OUT, results=RESULTS)
                )
