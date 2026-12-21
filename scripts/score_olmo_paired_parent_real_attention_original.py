"""Verify WikiText-2 and the original common tasks on the fixed attention swap."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import score_olmo_vocab_tail_attention_original as scorer
from eval_olmo_vocab_tail_radius import digest, read, seal, verify

from drydistill.eval_report import read_run
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab

SOURCE = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap")
ROLE = "rank384_real_attention"
OUT = SOURCE / "original_utility"


def freeze():
    construction = SOURCE / "construction.json"
    proof = read(construction)
    verify(SOURCE / "protocol.json", proof["protocol_sha256"])
    verify(SOURCE / "selection.json", proof["selection_sha256"])
    target = Path(proof["model"]["path"])
    if target.name != ROLE or proof["model"]["parameters"] != 6_849_500_672 or not proof["per_head_row_counts_preserved"]:
        raise ValueError("Unexpected physical attention exchange")
    settings = read(scorer.BASE)
    candidate = {}
    teacher_tokenizer = settings["frozen_files"]["teacher"]["tokenizer.json"]["sha256"]
    for name, mark in proof["model"]["sha256"].items():
        verify(target / name, mark)
        candidate[name] = {"path": str(target / name), "sha256": mark}
    if candidate["tokenizer.json"]["sha256"] != teacher_tokenizer:
        raise ValueError("The same-tokenizer project comparison changed")
    results = target.parent / "original_utility"
    teacher = {}
    for task in scorer.TASKS:
        source = scorer.PRIOR_RESULTS / task / "teacher"
        meta, data = read_run(source)
        if (meta["alias"] != "teacher" or meta["tokenizer_sha256"] != teacher_tokenizer
                or len(data[task]) != settings["datasets"][task]["documents"]):
            raise ValueError("The frozen teacher utility records differ")
        teacher[task] = {str(source / f): digest(source / f) for f in ("collected.json", f"{task}.jsonl")}
        output = results / task / "teacher"
        output.parent.mkdir(parents=True, exist_ok=True)
        if not output.exists():
            output.symlink_to(source.resolve(), target_is_directory=True)
        if output.resolve() != source.resolve():
            raise ValueError("Teacher archive link points to different inputs")
    files = (
        Path(__file__), Path(scorer.__file__), scorer.BASE, construction, SOURCE / "protocol.json",
        SOURCE / "qualification.json", SOURCE / "selection.json", Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/olmo_rope.py"),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    return seal(OUT / "protocol.json", {
        **settings, "model_paths": {"teacher": settings["model_paths"]["teacher"], ROLE: str(target)},
        "frozen_files": {"teacher": settings["frozen_files"]["teacher"], ROLE: candidate},
        "pins": {str(f): digest(f) for f in files}, "teacher": teacher,
        "purpose": "Original utility gate on the same native BF16 attention-swap checkpoint; no further construction "
                   "or candidate selection. The independent C4 decision remains separate.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--tasks", nargs="+", choices=scorer.TASKS, default=scorer.TASKS)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        target = Path(read(SOURCE / "construction.json")["model"]["path"])
        results = target.parent / "original_utility"
        with patch.multiple(scorer, ROLE=ROLE, TARGET=target, OUT=OUT, RESULTS=results,
                            load_vocab_tail=load_paired_parent_vocab):
            if args.action == "run":
                scorer.evaluate(args.tasks, args.device)
            else:
                scorer.locked()
                scorer.report_gate(SimpleNamespace(protocol=OUT / "protocol.json", output=OUT, results=results))
