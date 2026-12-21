"""Run the frozen OLMo general-accuracy gate for the admitted visible-BPE model."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan
from report_query_quality_gate import run as report_quality
from score_olmo_bpe_quality import NATIVE, TEACHER_RUNS

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump


def evaluate(args):
    final = args.plan.parent / "holdout_decision.json"
    registry = args.plan.parent / "evaluation_freeze.json"
    decision = json.loads(final.read_text())
    if not decision["selected"] or decision["protocol_sha256"] != sha256(registry):
        raise ValueError("The candidate must pass the preregistered byte-level holdout")
    protocol = source_plan(registry)
    construction = source_plan(args.plan)
    descriptor = protocol["arms"][decision["selected"]]
    folder = Path(descriptor["path"])
    refs = descriptor["files"]
    if any(sha256(folder / file) != digest for file, digest in refs.items()):
        raise ValueError("The checkpoint has changed since the byte-level evaluation")
    tokenizer_id = hashlib.sha256((refs["merge_graph.json"] + ":" + refs["visibility.json"]).encode()).hexdigest()
    lock = json.loads(NATIVE.read_text())
    alias = "visibility"
    lock["datasets"] = {task: lock["datasets"][task] for task in lock["gate"]["macro_tasks"]}
    lock["model_paths"] = {"teacher": lock["model_paths"]["teacher"], alias: str(folder)}
    lock["frozen_files"] = {"teacher": lock["frozen_files"]["teacher"],
                            alias: {name: {"sha256": digest} for name, digest in refs.items()}}
    # The reporter's tokenizer slot is a logical fingerprint, not a native tokenizer file.
    lock["frozen_files"][alias]["tokenizer.json"] = {
        "sha256": tokenizer_id, "components": ["merge_graph.json", "visibility.json"],
        "identity_rule": "sha256 of the colon-separated ordered component SHA256 strings",
    }
    lock["cross_tokenizer"] = {"teacher_quality_plan": sha256(NATIVE), "candidate_plan": sha256(args.plan),
                               "byte_holdout_certificate": sha256(final), "script": sha256(__file__)}
    args.report.mkdir(exist_ok=False, parents=True)
    report_protocol = args.report / "protocol.json"
    dump(report_protocol, lock)
    tokenizer = VisibleBPE.from_pretrained(folder)
    model = load_checkpoint(folder, args.device)
    count = sum(p.numel() for p in model.parameters())
    if count != construction["expected_student_parameters"]:
        raise ValueError("Unexpected physical parameter count")
    with olmo_layer_rope(model):
        for task, spec in lock["datasets"].items():
            original = TEACHER_RUNS / task / "teacher"
            prior, _ = read_run(original)
            settings = prior["protocol"]
            if (sha256(spec["file"]["path"]) != spec["file"]["sha256"]
                    or sha256("src/drydistill/eval_score.py") != settings["scorer"]
                    or sha256("src/drydistill/olmo_rope.py") != settings["olmo_layer_rope"]):
                raise ValueError("Teacher cache and student scoring protocols do not agree")
            prepared = task_inputs(Path(spec["data"]), task, tokenizer, settings, settings, None)
            rows = score_task(model, prepared, settings["logits_chunk"], settings["fused_cross_entropy"])
            if len(rows) != spec["documents"]:
                raise ValueError(f"Missing answer scores for {task}")
            target = args.results / task / alias
            target.mkdir(parents=True, exist_ok=False)
            shutil.copytree(original, args.results / task / "teacher")
            path = target / f"{task}.jsonl"
            save(path, rows, lines=True)
            save(target / "collected.json", {"protocol": settings, "tokenizer_sha256": tokenizer_id,
                 "data": prior["data"], "checkpoint": str(folder), "alias": alias, "source_hashes": refs,
                 "limit": None, "parameters": count, "tasks": {task: {"items": len(rows), "sha256": sha256(path)}}})
            print(task, len(rows), flush=True)
    report_quality(SimpleNamespace(protocol=report_protocol, results=args.results, output=args.report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo3_bpe_visibility/plan.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/query_compact/olmo3_bpe_visibility/general_quality"))
    parser.add_argument("--results", type=Path, default=Path("results/olmo3_bpe_visibility/general_quality"))
    parser.add_argument("--device", default="cuda:4")
    evaluate(parser.parse_args())
