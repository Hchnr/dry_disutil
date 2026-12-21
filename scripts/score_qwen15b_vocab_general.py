"""Measure the compact Qwen tied vocabulary on the frozen core MCQ gate."""

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from report_query_quality_gate import checked_runs, run as report_quality
from score_qwen15b_tied_tail import candidate, hash_weight, read
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

STUDY = Path("reports/query_compact/qwen15b_full_vocab_dedup")
REFERENCE = Path("reports/query_compact/olmo2_general_quality/protocol.json")
REPORT = STUDY / "general_quality"
RESULTS = Path("results/qwen15b_vocab_general")
COUNTS = {"piqa": 1838, "arc_easy": 2376, "hellaswag": 10042}


def make_protocol(args):
    plan_path, construction, independent = (STUDY / name for name in ("plan.json", "construction.json", "independent/decision.json"))
    previous = read(REFERENCE)
    plan, model, qualified = map(read, (plan_path, construction, independent))
    target = Path(model["model_path"])
    if (model["plan_sha256"] != sha256(plan_path) or qualified["passed"] != ["logical"]
            or qualified["summary_sha256"] != sha256(independent.parent / "summary.csv")
            or previous["gate"]["macro_tasks"] != list(COUNTS)
            or any(previous["datasets"][task]["documents"] != n for task, n in COUNTS.items())):
        raise ValueError("Expected the independent-qualified Qwen artifact and unchanged three-task gate")
    models = {"teacher": plan["source"], "logical": str(target)}
    hashes = {"teacher": plan["source_sha256"], "logical": {"config.json": model["config_sha256"],
              "mapping.json": model["mapping_sha256"], "tokenizer.json": model["tokenizer_sha256"],
              "model.safetensors": model["model_sha256"]}}
    sources = (Path(__file__), Path("scripts/score_qwen15b_tied_tail.py"), Path("scripts/compression_nll.py"),
               Path("scripts/report_query_quality_gate.py"), Path("src/drydistill/qwen_tied_tail.py"),
               Path("src/drydistill/eval_score.py"), Path("src/drydistill/eval_run.py"), Path("src/drydistill/eval_report.py"))
    return {"parameters": {"teacher": plan["teacher_parameters"], "logical": plan["parameters"]}, "model_paths": models,
            "frozen_files": {model: {name: {"sha256": value} for name, value in files.items()} for model, files in hashes.items()},
            "settings": {**previous["settings"], "rope": "native Qwen2 RoPE"},
            "datasets": {name: previous["datasets"][name] for name in COUNTS},
            "scorer": {**{str(path): sha256(path) for path in sources}, "src/drydistill/olmo_rope.py": "native-qwen2"},
            "gate": {name: previous["gate"][name] for name in ("macro_tasks", "macro_accuracy_lower_pp", "each_core_task_lower_pp")},
            "provenance": {str(path): sha256(path) for path in (plan_path, construction, independent, REFERENCE)},
            "device": args.device, "selection_questions": sum(COUNTS.values()), "new_teacher_scores": True}


@torch.inference_mode()
def evaluate(args, protocol):
    models = protocol["model_paths"]
    settings = protocol["settings"]
    for role, directory in models.items():
        candidate_path = Path(directory)
        files = {name: spec["sha256"] for name, spec in protocol["frozen_files"][role].items()}
        if any(hash_weight(candidate_path / name) != checksum for name, checksum in files.items()):
            raise ValueError(f"The physical checkpoint changed: {role}")
        for task, spec in protocol["datasets"].items():
            if any(sha256(spec[name]["path"]) != spec[name]["sha256"] for name in ("file", "manifest")):
                raise ValueError(f"Changed original input for {task}")
        tokenizer = Tokenizer.from_file(str(candidate_path / "tokenizer.json"))
        net = load_checkpoint(candidate_path, args.device) if role == "teacher" else candidate(candidate_path, args.device, "logical")
        count = sum(p.numel() for p in net.parameters())
        if count != protocol["parameters"][role] or net.config.vocab_size != 151936 or net.dtype != torch.bfloat16:
            raise ValueError("Unexpected physical Qwen model")
        score_settings = {**settings, "precision": "bfloat16", "fused_cross_entropy": True,
                          "olmo_layer_rope": "native-qwen2", "scorer": protocol["scorer"]["src/drydistill/eval_score.py"]}
        for task, spec in protocol["datasets"].items():
            folder = args.results / task / role
            marker = folder / "collected.json"
            if marker.exists():
                checked_runs(protocol, args.results, role, task)
                continue
            inputs = task_inputs(Path(spec["data"]), task, tokenizer, settings, settings, None)
            rows = score_task(net, inputs, settings["logits_chunk"], True)
            if len(rows) != spec["documents"]:
                raise ValueError(f"Incomplete original MCQ answers for {task}")
            folder.mkdir(parents=True, exist_ok=True)
            scored = folder / f"{task}.jsonl"
            save(scored, rows, lines=True)
            save(marker, {"alias": role, "checkpoint": directory, "parameters": count, "source_hashes": files,
                          "tokenizer_sha256": files["tokenizer.json"], "limit": None, "protocol": score_settings,
                          "data": {task: {"sha256": spec["file"]["sha256"], "items": spec["documents"]}},
                          "tasks": {task: {"items": len(rows), "sha256": sha256(scored)}}})
            print(role, task, len(rows), flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    report_quality(SimpleNamespace(protocol=args.report / "protocol.json", output=args.report, results=args.results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    args = parser.parse_args()
    path = args.report / "protocol.json"
    protocol = make_protocol(args)
    if path.exists() and read(path) != protocol:
        raise ValueError("The frozen Qwen quality protocol changed")
    if args.action == "freeze" and not path.exists():
        args.report.mkdir(parents=True, exist_ok=True)
        save(path, protocol)
    if args.action == "evaluate":
        if not path.exists():
            raise ValueError("Freeze the three-task Qwen protocol before scoring")
        evaluate(args, protocol)
