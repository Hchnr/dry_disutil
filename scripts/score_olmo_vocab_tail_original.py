"""Score both frozen one-sided artifacts under the original project's utility gate."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compression_nll as scoring
import torch
from eval_olmo_vocab_tail_sides import FORMAL, ROOT, TEACHER, WORK, read, seal, verify
from report_query_quality_gate import run as report_gate
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import task_inputs
from drydistill.olmo_vocab_tail import load_vocab_tail

ARMS = ("input", "head")
REPORT = ROOT / "original_utility"
RUNS = WORK / "original_utility"
ORIGINAL = Path("reports/query_compact/quality_gate_protocol.json")
TEACHER_SCORES = Path("results/query_quality_gate")


def freeze():
    previous = read(ORIGINAL)
    cropped = {t: previous["datasets"][t] for t in FORMAL}
    records = {role: read(ROOT / f"{role}.json") for role in ARMS}
    path = {"teacher": str(TEACHER), **{role: str(WORK / role) for role in ARMS}}
    names = ("model.safetensors", "mapping.json", "config.json", "tokenizer.json")
    frozen = {"teacher": previous["frozen_files"]["teacher"]}
    for role in ARMS:
        folder = WORK / role
        f = records[role]
        verify(folder / "model.safetensors", f["weight_sha256"])
        verify(folder / "mapping.json", f["mapping_sha256"])
        verify(folder / "tokenizer.json", f["tokenizer_sha256"])
        frozen[role] = {n: {"path": str(folder / n), "sha256": sha256(folder / n)} for n in names}
    raw_sources = {}
    for task in FORMAL:
        folder = TEACHER_SCORES / task / "teacher"
        meta, rows = read_run(folder)
        if (len(rows[task]) != cropped[task]["documents"]
                or meta["tokenizer_sha256"] != previous["frozen_files"]["teacher"]["tokenizer.json"]["sha256"]
                or meta["protocol"]["scorer"] != previous["scorer"]["src/drydistill/eval_score.py"]
                or meta["data"][task]["sha256"] != cropped[task]["file"]["sha256"]):
            raise ValueError("The original teacher data is not the published score")
        raw_sources[task] = {str(folder / n): sha256(folder / n) for n in ("collected.json", f"{task}.jsonl")}
        target = RUNS / task / "teacher"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(folder.resolve(), target_is_directory=True)
        if target.resolve() != folder.resolve():
            raise ValueError("The pinned teacher score destination changed")
    report_sources = [ORIGINAL, ROOT / "plan.json", ROOT / "decision.json", ROOT / "head.json", ROOT / "input.json",
                      ROOT / "layout_audit.json", ROOT / "teacher_source_audit.json", Path(__file__),
                      Path(scoring.__file__), Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py")]
    REPORT.mkdir(parents=True, exist_ok=True)
    return seal(REPORT / "protocol.json",
                {**previous, "datasets": cropped, "model_paths": path, "frozen_files": frozen,
                 "purpose": "Supplemental original gate on both unchanged physical artifacts after the recorded "
                            "strict language failure. All core tasks, exact original protocol, no candidate selection.",
                 "pinned": {str(f): sha256(f) for f in report_sources}, "teacher_raw": raw_sources})


def locked():
    plan = read(REPORT / "protocol.json")
    for file, expected in plan["pinned"].items():
        verify(Path(file), expected)
    for sources in plan["teacher_raw"].values():
        for file, expected in sources.items():
            verify(Path(file), expected)
    return plan


@torch.inference_mode()
def evaluate(role, device):
    plan = locked()
    checkpoint = Path(plan["model_paths"][role])
    for filename, record in plan["frozen_files"][role].items():
        verify(checkpoint / filename, record["sha256"])
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    settings = plan["settings"]
    # The original scorer provides unchanged packing, metadata, choice normalization and record format.
    with patch.object(scoring, "load_checkpoint", load_vocab_tail):
        for task, spec in plan["datasets"].items():
            directory = Path(spec["data"])
            verify(Path(spec["file"]["path"]), spec["file"]["sha256"])
            corpus = read(directory / "manifest.json")[task]
            prepared = task_inputs(directory, task, tokenizer, settings, settings, None)
            args = SimpleNamespace(output=RUNS / task, context=settings["context_length"],
                                   tokens_per_batch=settings["tokens_per_batch"], logits_chunk=settings["logits_chunk"],
                                   fused=True, olmo_layer_rope=True, device=device)
            scoring.collect(args, task, corpus, sha256(checkpoint / "tokenizer.json"), prepared, role, checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--role", choices=ARMS)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "report":
        locked()
        report_gate(SimpleNamespace(protocol=REPORT / "protocol.json", output=REPORT, results=RUNS))
    elif args.role:
        evaluate(args.role, args.device)
    else:
        parser.error("run requires a role")
