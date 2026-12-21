"""Apply the original OLMo quality gate to the fixed attention-metric artifact."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compression_nll as scoring
from eval_olmo_vocab_tail_attention_metric import LOCK, PRIOR, ROOT, TARGET, WORK
from eval_olmo_vocab_tail_radius import digest, read, seal, verify
from report_query_quality_gate import run as report_gate
from tokenizers import Tokenizer

from drydistill.eval_report import read_run
from drydistill.eval_run import task_inputs
from drydistill.olmo_vocab_tail import load_vocab_tail

PRIOR_QUALITY = PRIOR / "original_utility"
PRIOR_RESULTS = WORK.with_name(PRIOR.name) / "original_utility"
OUT = ROOT / "original_utility"
RESULTS = WORK / "original_utility"
BASE = PRIOR_QUALITY / "protocol.json"
TASKS = ("wiki_test", "piqa", "arc_easy", "hellaswag")
ROLE = "input_attention_metric"


def freeze():
    original = read(BASE)
    status = read(ROOT / "decision.json")
    payload = read(ROOT / "metric.json")
    if status["strict_pass"]:
        raise ValueError("This supplemental lock is for the fixed strict-gate failure")
    verify(LOCK, status["plan_sha256"])
    verify(LOCK, payload["plan_sha256"])
    verify(TARGET / "model.safetensors", payload["model_sha256"])
    verify(TARGET / "tokenizer.json", original["frozen_files"]["teacher"]["tokenizer.json"]["sha256"])
    fixed = {
        n: {"path": str(TARGET / n), "sha256": digest(TARGET / n)}
        for n in ("config.json", "mapping.json", "tokenizer.json")
    }
    fixed["model.safetensors"] = {
        "path": str(TARGET / "model.safetensors"),
        "sha256": payload["model_sha256"],
    }
    teacher = {}
    for task in TASKS:
        source = PRIOR_RESULTS / task / "teacher"
        meta, scores = read_run(source)
        if (
            meta["alias"] != "teacher"
            or meta["tokenizer_sha256"] != fixed["tokenizer.json"]["sha256"]
            or len(scores[task]) != original["datasets"][task]["documents"]
        ):
            raise ValueError("Unexpected old baseline record")
        teacher[task] = {str(source / n): digest(source / n) for n in ("collected.json", f"{task}.jsonl")}
        target = RESULTS / task / "teacher"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(source.resolve(), target_is_directory=True)
        if target.resolve() != source.resolve():
            raise ValueError("Changed original teacher scores")
    OUT.mkdir(exist_ok=True, parents=True)
    files = [
        BASE,
        LOCK,
        ROOT / "decision.json",
        ROOT / "metric.json",
        Path(__file__),
        Path(scoring.__file__),
        Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_rope.py"),
    ]
    return seal(
        OUT / "protocol.json",
        {
            **original,
            "model_paths": {"teacher": original["model_paths"]["teacher"], ROLE: str(TARGET)},
            "frozen_files": {"teacher": original["frozen_files"]["teacher"], ROLE: fixed},
            "purpose": "Supplemental original utility on the single previously fixed physical artifact. "
            "The independent strict gate stays failed. No new candidate selection.",
            "pins": {str(path): digest(path) for path in files},
            "teacher": teacher,
        },
    )


def locked():
    record = read(OUT / "protocol.json")
    for path, value in record["pins"].items():
        verify(Path(path), value)
    for cache in record["teacher"].values():
        for path, value in cache.items():
            verify(Path(path), value)
    return record


def evaluate(tasks, device):
    plan = locked()
    for name, mark in plan["frozen_files"][ROLE].items():
        verify(TARGET / name, mark["sha256"])
    tokenizer_path = TARGET / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    settings = plan["settings"]
    with patch.object(scoring, "load_checkpoint", load_vocab_tail):
        for task in tasks:
            spec = plan["datasets"][task]
            directory = Path(spec["data"])
            verify(Path(spec["file"]["path"]), spec["file"]["sha256"])
            corpus = read(directory / "manifest.json")[task]
            prepared = task_inputs(directory, task, tokenizer, settings, settings, None)
            args = SimpleNamespace(
                output=RESULTS / task,
                context=settings["context_length"],
                tokens_per_batch=settings["tokens_per_batch"],
                logits_chunk=settings["logits_chunk"],
                fused=True,
                olmo_layer_rope=True,
                device=device,
            )
            scoring.collect(args, task, corpus, digest(tokenizer_path), prepared, ROLE, TARGET)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run", "report"))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--device", default="cuda:4")
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run":
        evaluate(args.tasks, args.device)
    else:
        locked()
        report_gate(SimpleNamespace(protocol=OUT / "protocol.json", output=OUT, results=RESULTS))
