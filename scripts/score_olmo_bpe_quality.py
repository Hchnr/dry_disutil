"""Evaluate text-identical multiple-choice tasks under the changed BPE vocabulary."""

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from compression_nll import fingerprint, load_checkpoint
from olmo_bpe_weight_trim import source_plan
from report_query_quality_gate import run as quality_report
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

NATIVE = Path("reports/query_compact/quality_gate_protocol.json")
TEACHER_RUNS = Path("results/query_quality_gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--device", default="cuda:7")
    args = parser.parse_args()
    construction = source_plan(args.plan)
    certificate = args.plan.parent / "holdout_decision.json"
    decision = json.loads(certificate.read_text())
    if not decision["admitted"] or decision["plan_sha256"] != sha256(args.plan):
        raise ValueError("Only the original admitted BPE candidate enters general quality evaluation")
    alias = "trimmed"
    model_path = Path(construction["candidates"]["weight"])
    mapping_path = model_path / "mapping.json"
    weights = json.loads(mapping_path.read_text())
    if (weights["plan_sha256"] != sha256(args.plan) or weights["model_sha256"] != sha256(model_path / "model.safetensors")
            or weights["tokenizer_sha256"] != sha256(model_path / "tokenizer.json")):
        raise ValueError("Unexpected BPE candidate state")
    plan = json.loads(NATIVE.read_text())
    plan["datasets"] = {task: plan["datasets"][task] for task in plan["gate"]["macro_tasks"]}
    plan["model_paths"] = {"teacher": plan["model_paths"]["teacher"], alias: str(model_path)}
    plan["frozen_files"] = {"teacher": plan["frozen_files"]["teacher"], alias: {
        name: {"sha256": sha256(model_path / name)} for name in ("config.json", "mapping.json", "tokenizer.json")}}
    plan["cross_tokenizer"] = {"teacher_quality_plan": sha256(NATIVE), "candidate_construction_plan": sha256(args.plan),
                               "candidate_byte_holdout": sha256(certificate), "script": sha256(__file__),
                               "scope": "Text-identical multiple-choice only. Language modeling is evaluated per UTF-8 byte."}
    args.report.mkdir(parents=True, exist_ok=False)
    protocol_path = args.report / "protocol.json"
    dump(protocol_path, plan)
    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    model = load_checkpoint(model_path, args.device)
    with olmo_layer_rope(model, enabled=True):
        for task, spec in plan["datasets"].items():
            source = TEACHER_RUNS / task / "teacher"
            prior, _ = read_run(source)
            protocol = prior["protocol"]
            if (sha256(spec["file"]["path"]) != spec["file"]["sha256"]
                    or sha256("src/drydistill/eval_score.py") != protocol["scorer"]
                    or sha256("src/drydistill/olmo_rope.py") != protocol["olmo_layer_rope"]):
                raise ValueError("Old scores differ from the current native scoring protocol")
            # The shared raw prompt must still be an exact prefix for every choice in the new BPE.
            prepared = task_inputs(Path(spec["data"]), task, tokenizer, protocol, protocol, None)
            rows = score_task(model, prepared, protocol["logits_chunk"], protocol["fused_cross_entropy"])
            if len(rows) != spec["documents"]:
                raise ValueError(f"Incomplete multiple-choice evaluation: {task}")
            target = args.results / task / alias
            target.mkdir(parents=True, exist_ok=False)
            shutil.copytree(source, args.results / task / "teacher")
            raw = target / f"{task}.jsonl"
            save(raw, rows, lines=True)
            save(target / "collected.json", {"protocol": protocol, "tokenizer_sha256": weights["tokenizer_sha256"],
                 "data": prior["data"], "checkpoint": str(model_path), "alias": alias,
                 "source_hashes": fingerprint(model_path), "limit": None,
                 "parameters": sum(param.numel() for param in model.parameters()),
                 "tasks": {task: {"items": len(rows), "sha256": sha256(raw)}}})
            print(task, len(rows), flush=True)
    quality_report(SimpleNamespace(protocol=protocol_path, results=args.results, output=args.report))


if __name__ == "__main__":
    main()
