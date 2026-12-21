"""Apply the original project quality gate to the pre-existing uniform Qwen FFN."""

import argparse
import gc
import shutil
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from report_query_quality_gate import checked_runs, run as report_quality
from score_qwen15b_tied_tail import hash_weight, read
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

STUDY = Path("reports/query_compact/qwen15b_ffn_ridge_fold")
REFERENCE = Path("reports/query_compact/olmo2_general_quality/protocol.json")
QWEN = Path("reports/query_compact/qwen15b_full_vocab_dedup/general_quality/protocol.json")
CACHE = Path("results/qwen15b_vocab_general")
REPORT = STUDY / "general_quality"
RESULTS = Path("results/qwen15b_ffn_ridge_general")
COUNTS = {"wiki_test": 60, "piqa": 1838, "arc_easy": 2376, "hellaswag": 10042}


def protocol(args):
    study_path, physical_path, old_decision = (STUDY / name for name in ("plan.json", "construction.json", "development/decision.json"))
    old_results = STUDY / "development/summary.csv"
    original, qwen, study, export, rejected = map(read, (REFERENCE, QWEN, study_path, physical_path, old_decision))
    if (export["plan_sha256"] != sha256(study_path) or rejected["summary_sha256"] != sha256(old_results)
            or "uniform" in rejected["passed"] or qwen["model_paths"]["teacher"] != study["source"]
            or qwen["settings"] != {**original["settings"], "rope": "native Qwen2 RoPE"}
            or {name: data["documents"] for name, data in original["datasets"].items()} != COUNTS):
        raise ValueError("Changed the frozen uniform entity, the PG-19/C4 decision, or the original general quality gate")
    cache = {}
    for task, spec in qwen["datasets"].items():
        if spec != original["datasets"][task] or task == "wiki_test":
            raise ValueError(f"Unexpected cached score protocol for {task}")
        folder = CACHE / task / "teacher"
        checked_runs(qwen, CACHE, "teacher", task)
        cache[task] = {name: sha256(folder / name) for name in ("collected.json", f"{task}.jsonl")}
    files = {"teacher": qwen["frozen_files"]["teacher"],
             "uniform": {name: {"sha256": checksum} for name, checksum in export["arms"]["uniform"].items()}}
    source = (Path(__file__), Path("scripts/compression_nll.py"), Path("scripts/report_query_quality_gate.py"),
              Path("src/drydistill/eval_score.py"), Path("src/drydistill/eval_run.py"), Path("src/drydistill/eval_report.py"))
    return {"parameters": {"teacher": study["teacher_parameters"], "uniform": study["parameters"]},
            "model_paths": {"teacher": study["source"], "uniform": str(Path(study["work"]) / "uniform")},
            "frozen_files": files, "settings": qwen["settings"], "datasets": original["datasets"], "gate": original["gate"],
            "provenance": {str(path): sha256(path) for path in (REFERENCE, QWEN, study_path, physical_path, old_decision, old_results)},
            "scorer": {**{str(p): sha256(p) for p in source}, "src/drydistill/olmo_rope.py": "native-qwen2"},
            "teacher_cache": str(CACHE), "teacher_cache_hashes": cache, "device": args.device,
            "exact_selection_questions": sum(COUNTS.values()) - COUNTS["wiki_test"],
            "scope": "Retrospective use of the previously fixed project WikiText and core MCQ quality gate on the pre-existing uniform model. The earlier PG-19/C4 +2% gate result and withheld holdout remain separate."}


@torch.inference_mode()
def evaluate(args, lock):
    settings = lock["settings"]
    for task, expected in lock["teacher_cache_hashes"].items():
        original = Path(lock["teacher_cache"]) / task / "teacher"
        target = args.results / task / "teacher"
        if any(sha256(original / name) != checksum for name, checksum in expected.items()):
            raise ValueError("Changed audited Qwen teacher MCQ cache")
        if not target.exists():
            shutil.copytree(original, target)
        if any(sha256(target / name) != checksum for name, checksum in expected.items()):
            raise ValueError("Copied teacher scores differ from the audited cache")
    for role, path in lock["model_paths"].items():
        checkpoint = Path(path)
        fingerprints = {name: info["sha256"] for name, info in lock["frozen_files"][role].items()}
        if any(hash_weight(checkpoint / name) != fingerprint for name, fingerprint in fingerprints.items()):
            raise ValueError(f"The fixed original checkpoint changed for {role}")
        tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        model = load_checkpoint(checkpoint, args.device)
        count = sum(p.numel() for p in model.parameters())
        if count != lock["parameters"][role] or model.config.vocab_size != 151936 or model.dtype != torch.bfloat16:
            raise ValueError("Unexpected dense native Qwen weights")
        note = {**settings, "precision": "bfloat16", "fused_cross_entropy": True,
                "olmo_layer_rope": "native-qwen2", "scorer": lock["scorer"]["src/drydistill/eval_score.py"]}
        for task, spec in lock["datasets"].items():
            if any(sha256(spec[name]["path"]) != spec[name]["sha256"] for name in ("manifest", "file")):
                raise ValueError(f"Changed input manifest or original text for {task}")
            folder = args.results / task / role
            marker = folder / "collected.json"
            if marker.exists():
                checked_runs(lock, args.results, role, task)
                continue
            prepared = task_inputs(Path(spec["data"]), task, tokenizer, settings, settings, None)
            rows = score_task(model, prepared, settings["logits_chunk"], True)
            if len(rows) != spec["documents"]:
                raise ValueError("Incomplete frozen general evaluation")
            folder.mkdir(parents=True, exist_ok=True)
            destination = folder / f"{task}.jsonl"
            save(destination, rows, lines=True)
            save(marker, {"alias": role, "checkpoint": path, "parameters": count, "source_hashes": fingerprints,
                          "tokenizer_sha256": fingerprints["tokenizer.json"], "limit": None, "protocol": note,
                          "data": {task: {"sha256": spec["file"]["sha256"], "items": spec["documents"]}},
                          "tasks": {task: {"items": len(rows), "sha256": sha256(destination)}}})
            print(role, task, len(rows), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    args.protocol, args.output = args.report / "protocol.json", args.report
    report_quality(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    args = parser.parse_args()
    path = args.report / "protocol.json"
    lock = protocol(args)
    if path.exists() and read(path) != lock:
        raise ValueError("The frozen Qwen project gate changed")
    if args.action == "freeze" and not path.exists():
        args.report.mkdir(parents=True, exist_ok=True)
        save(path, lock)
    if args.action == "evaluate":
        if not path.exists():
            raise ValueError("Freeze the Qwen project gate before evaluation")
        evaluate(args, lock)
