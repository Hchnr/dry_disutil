"""Apply the original frozen English multiple-choice gate to the exact context-rebalanced model."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from report_query_quality_gate import checked_runs
from report_query_quality_gate import run as report_quality
from score_olmo_bpe_quality import NATIVE, TEACHER_RUNS
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope

ROOT = Path("reports/query_compact/olmo3_bpe_visibility/context_rebalanced")
ALIAS = "context_rebalanced"
FILES = ("config.json", "generation_config.json", "merge_graph.json", "visibility.json", "mapping.json", "model.safetensors")
COUNTS = {"piqa": 1838, "arc_easy": 2376, "hellaswag": 10042}


def read_json(path):
    return json.loads(Path(path).read_text())


def audit_prefix(rows, tokenizer, context):
    count = 0
    for start in range(0, len(rows), 256):
        part = rows[start:start + 256]
        prompts = tokenizer.encode_batch([row["prompt"] for row in part], add_special_tokens=False)
        choices = iter(tokenizer.encode_batch([
            row["prompt"] + choice for row in part for choice in row["choices"]
        ], add_special_tokens=False))
        for row, prompt in zip(part, prompts, strict=True):
            if not prompt.ids or tokenizer.decode(prompt.ids, skip_special_tokens=False) != row["prompt"]:
                raise ValueError(f"The locked prompt does not roundtrip: {row['id']}")
            packed = len(prompt.ids)
            for choice in row["choices"]:
                full = next(choices).ids
                if (full[:len(prompt.ids)] != prompt.ids or len(full) <= len(prompt.ids)
                        or tokenizer.decode(full, skip_special_tokens=False) != row["prompt"] + choice):
                    raise ValueError(f"A raw choice crosses the exact prompt prefix: {row['id']}")
                packed += len(full) - len(prompt.ids) - 1
                count += 1
            if packed > context:
                raise ValueError(f"The original frozen packed context was exceeded: {row['id']}")
    return count


def freeze(args):
    if (args.report / "protocol.json").exists():
        raise ValueError("The existing context-rebalanced gate is frozen")
    construction = read_json(args.plan)
    model = Path(construction["output"])
    info = read_json(model / "mapping.json")
    fresh = args.plan.parent / "fresh_opus"
    fresh_decision = read_json(fresh / "decision.json")
    fresh_model = read_json(fresh / "plan.json")["models"]["ascii"]
    locked = fresh_model["files"]
    if (
        info["arm"] != ALIAS or info["plan_sha256"] != sha256(args.plan)
        or info["parameters"] != construction["expected_student_parameters"]
        or info["parameters"] != 6_791_753_728 or info["new_calibration_tokens"] != 0
        or not fresh_decision["fresh_joint_admitted"] or fresh_decision["plan_sha256"] != sha256(fresh / "plan.json")
        or fresh_model["path"] != str(model) or fresh_model["parameters"] != info["parameters"]
        or set(locked) != set(FILES) or info["model_sha256"] != locked["model.safetensors"]
        or info["tokenizer_sha256"] != locked["merge_graph.json"] or info["visibility_sha256"] != locked["visibility.json"]
    ):
        raise ValueError("The exact fixed context-rebalanced OPUS-qualified entity is required")
    if any(sha256(model / name) != digest for name, digest in locked.items() if name != "model.safetensors"):
        raise ValueError("A physical candidate metadata or tokenizer file changed")
    protocol = read_json(NATIVE)
    if protocol["gate"]["macro_tasks"] != list(COUNTS):
        raise ValueError("The original English multiple-choice task list changed")
    graph_id, visibility_id = (locked[name] for name in ("merge_graph.json", "visibility.json"))
    ids = read_json(model / "visibility.json")["student_to_graph_ids"]
    teacher = Path(protocol["model_paths"]["teacher"])
    if (ids != info["student_to_teacher_ids"] or len(ids) != read_json(model / "config.json")["vocab_size"]
            or sha256(teacher / "tokenizer.json") != graph_id):
        raise ValueError("The visible IDs or original BPE graph changed")
    composite = hashlib.sha256(f"{graph_id}:{visibility_id}".encode()).hexdigest()
    protocol["datasets"] = {task: protocol["datasets"][task] for task in COUNTS}
    protocol["model_paths"] = {"teacher": str(teacher), ALIAS: str(model)}
    protocol["frozen_files"] = {"teacher": protocol["frozen_files"]["teacher"],
                                ALIAS: {name: {"sha256": digest} for name, digest in locked.items()}}
    protocol["frozen_files"][ALIAS]["tokenizer.json"] = {"sha256": composite, "components": ["merge_graph.json", "visibility.json"]}
    protocol["cross_tokenizer"] = {
        "native_protocol_sha256": sha256(NATIVE), "candidate_plan_sha256": sha256(args.plan),
        "fresh_opus_plan_sha256": sha256(fresh / "plan.json"), "fresh_opus_decision_sha256": sha256(fresh / "decision.json"),
        "script_sha256": sha256(__file__), "visible_bpe_sha256": sha256("src/drydistill/bpe_visibility.py"),
        "reporter_sha256": sha256("scripts/report_query_quality_gate.py"), "device": args.device,
    }
    tokenizer = VisibleBPE.from_pretrained(model)
    dense_tokenizer = Tokenizer.from_file(str(teacher / "tokenizer.json"))
    covering = {}
    for task, spec in protocol["datasets"].items():
        cache = TEACHER_RUNS / task / "teacher"
        _, recorded = checked_runs(protocol, TEACHER_RUNS, "teacher", task)
        if any(sha256(spec[key]["path"]) != spec[key]["sha256"] for key in ("file", "manifest")):
            raise ValueError(f"A frozen original prompt file changed: {task}")
        rows = list(read_jsonl(spec["file"]["path"]))
        if len(rows) != COUNTS[task] or {r["id"]: r["label"] for r in rows} != {r["id"]: r["label"] for r in recorded}:
            raise ValueError(f"The original teacher/cache label alignment changed: {task}")
        context = protocol["settings"]["context_length"]
        full, visible = (audit_prefix(rows, encoding, context) for encoding in (dense_tokenizer, tokenizer))
        if full != visible:
            raise ValueError(f"A choice was lost during tokenizer preflight: {task}")
        covering[task] = {"items": len(rows), "choices_verified_on_both": full,
                          "teacher_row_sha256": sha256(cache / f"{task}.jsonl"),
                          "teacher_receipt_sha256": sha256(cache / "collected.json")}
        print("Exact original prompt and choice preflight", task, len(rows), full, flush=True)
    protocol["cross_tokenizer"]["paired_preflight"] = covering
    args.report.mkdir(parents=True, exist_ok=True)
    save(args.report / "protocol.json", protocol)


@torch.inference_mode()
def evaluate(args):
    report_protocol = args.report / "protocol.json"
    protocol = read_json(report_protocol)
    proof = protocol["cross_tokenizer"]
    if (proof["script_sha256"] != sha256(__file__) or proof["native_protocol_sha256"] != sha256(NATIVE)
            or proof["visible_bpe_sha256"] != sha256("src/drydistill/bpe_visibility.py")
            or proof["reporter_sha256"] != sha256("scripts/report_query_quality_gate.py") or proof["device"] != args.device
            or any(sha256(path) != digest for path, digest in protocol["scorer"].items())):
        raise ValueError("A frozen scorer, tokenizer implementation or GPU assignment changed")
    folder = Path(protocol["model_paths"][ALIAS])
    files = protocol["frozen_files"][ALIAS]
    refs = {name: files[name]["sha256"] for name in FILES}
    if any(sha256(folder / file) != digest for file, digest in refs.items()):
        raise ValueError("A frozen visible-BPE artifact has changed")
    model = load_checkpoint(folder, args.device)
    tokenizer = VisibleBPE.from_pretrained(folder)
    count = sum(p.numel() for p in model.parameters())
    if count != 6_791_753_728 or any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("Unexpected physical candidate BF16 size")
    with olmo_layer_rope(model):
        for task, spec in protocol["datasets"].items():
            original = TEACHER_RUNS / task / "teacher"
            prior, _ = read_run(original)
            witness = proof["paired_preflight"][task]
            settings = prior["protocol"]
            if (sha256(spec["file"]["path"]) != spec["file"]["sha256"]
                    or sha256(original / f"{task}.jsonl") != witness["teacher_row_sha256"]
                    or sha256(original / "collected.json") != witness["teacher_receipt_sha256"]
                    or not settings["fused_cross_entropy"] or settings["precision"] != "bfloat16"):
                raise ValueError(f"A locked input or dense teacher cache changed: {task}")
            target = args.results / task / ALIAS
            if (target / "collected.json").is_file():
                checked_runs(protocol, args.results, ALIAS, task)
                continue
            prepared = task_inputs(Path(spec["data"]), task, tokenizer, settings, settings, None)
            rows = score_task(model, prepared, settings["logits_chunk"], settings["fused_cross_entropy"])
            if len(rows) != witness["items"]:
                raise ValueError(f"Incomplete exact choice scoring: {task}")
            target.mkdir(parents=True, exist_ok=True)
            shutil.copytree(original, args.results / task / "teacher", dirs_exist_ok=True)
            path = target / f"{task}.jsonl"
            save(path, rows, lines=True)
            save(target / "collected.json", {"protocol": settings, "tokenizer_sha256": files["tokenizer.json"]["sha256"],
                 "data": prior["data"], "checkpoint": str(folder), "alias": ALIAS, "source_hashes": refs,
                 "limit": None, "parameters": count, "tasks": {task: {"items": len(rows), "sha256": sha256(path)}}})
            print("Scored", task, len(rows), flush=True)
    report_quality(SimpleNamespace(protocol=report_protocol, results=args.results, output=args.report))
    archive_choices(args, protocol)


def archive_choices(args, protocol):
    path = args.report / "choice_log_probabilities.csv"
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("task", "id", "label", "teacher_prediction", "candidate_prediction", "raw_choices_sha256",
                         "teacher_choice_tokens", "candidate_choice_tokens", "teacher_log_likelihoods", "candidate_log_likelihoods"))
        for task, spec in protocol["datasets"].items():
            _, teacher = checked_runs(protocol, args.results, "teacher", task)
            _, candidate = checked_runs(protocol, args.results, ALIAS, task)
            inputs = {row["id"]: row for row in read_jsonl(spec["file"]["path"])}
            for dense, visible in zip(teacher, candidate, strict=True):
                raw = inputs[dense["id"]]
                if (dense["id"], dense["label"]) != (visible["id"], visible["label"]) or raw["label"] != dense["label"]:
                    raise ValueError(f"A paired raw record changed: {task}/{dense['id']}")
                choices = hashlib.sha256(json.dumps(raw["choices"], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
                writer.writerow((task, dense["id"], dense["label"], dense["pred"], visible["pred"], choices,
                                 json.dumps(dense["tokens"]), json.dumps(visible["tokens"]),
                                 json.dumps(dense["log_likelihoods"]), json.dumps(visible["log_likelihoods"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--plan", type=Path, default=ROOT / "plan.json")
    parser.add_argument("--report", type=Path, default=ROOT / "general_quality")
    parser.add_argument("--results", type=Path, default=Path("results/olmo3_bpe_visibility/context_rebalanced_general"))
    parser.add_argument("--device", choices=("cuda:0", "cuda:1"), default="cuda:0")
    args = parser.parse_args()
    (freeze if args.action == "freeze" else evaluate)(args)
