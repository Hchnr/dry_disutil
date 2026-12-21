"""Score the one fused FFN128 transfer against two frozen OLMo utility references."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from compression_nll import load_checkpoint
from report_query_quality_gate import checked_runs, row_result
from safetensors import safe_open
from score_olmo_channel_swap_choices import same_token_ids
from score_olmo_context_rebalanced_choices import audit_prefix
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import paired_accuracy, read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope
from scripts import transfer_olmo31_ffn128_topology as transfer
from scripts.math_code_readiness import read_json

ALIAS = "fused31_transfer"
PUBLIC, DENSE = "teacher", "directional-code31"
REPORT = transfer.REPORT / "fused_utility"
COMMON = Path("reports/query_compact/quality_gate_protocol.json")
DENSE_REPORT = transfer.revision.UTILITY
COMMON_CACHE = Path("results/query_quality_gate")
DENSE_CACHE = transfer.revision.ROOT / "general"
TASKS = {"piqa": 1838, "arc_easy": 2376, "hellaswag": 10042}


def check_cache(protocol, root, alias, task):
    metadata, rows = checked_runs(protocol, root, alias, task)
    prefix = root / task / alias
    markers = {name: sha256(prefix / name) for name in ("collected.json", f"{task}.jsonl")}
    return metadata, rows, markers


def freeze(args):
    original, dense = read_json(COMMON), read_json(DENSE_REPORT / "protocol.json")
    topology = read_json(transfer.LOCK)
    receipt_path = transfer.receipt(ALIAS)
    receipt = read_json(receipt_path)
    target = transfer.ART / ALIAS
    if (Path(receipt["path"]) != target or receipt["protocol_sha256"] != sha256(transfer.LOCK)
            or not receipt["ffn128_transferred"] or receipt["parameters"] != topology["expected_parameters"]
            or receipt["source_receipt_sha256"] != dense["frozen_files"][DENSE]["fusion.json"]["sha256"]
            or receipt["source_receipt_sha256"] != sha256(transfer.RECEIPTS["fused31"])
            or transfer.SOURCE["fused31"] != Path(dense["model_paths"][DENSE])
            or read_json(target / "mapping.json") != receipt
            or any(receipt[key] != 0 for key in ("new_calibration_tokens", "model_forwards", "model_backwards"))):
        raise ValueError("The new artifact is not the exact registered topology transfer of the dense control")
    expected_files = {"model.safetensors": receipt["weight_sha256"], "config.json": receipt["config_sha256"],
                      "tokenizer.json": receipt["tokenizer_sha256"], "mapping.json": sha256(target / "mapping.json")}
    if any(sha256(target / file) != expected for file, expected in expected_files.items() if file != "model.safetensors"):
        raise ValueError("Changed frozen model config, tokenizer, or map")
    with safe_open(target / "model.safetensors", framework="pt", device="cpu") as physical:
        count = sum(math.prod(physical.get_slice(key).get_shape()) for key in physical.keys())
        if count != receipt["parameters"] or len(physical.keys()) != 355:
            raise ValueError("Unexpected physical Safetensors tensor count or size")
    if (original["settings"] != dense["settings"] or original["gate"] != dense["gate"]
            or original["scorer"] != dense["scorer"] or any(sha256(file) != expected for file, expected in original["scorer"].items())
            or original["model_paths"][PUBLIC] != dense["model_paths"][PUBLIC]
            or original["frozen_files"][PUBLIC] != dense["frozen_files"][PUBLIC]
            or original["gate"]["macro_tasks"] != list(TASKS)):
        raise ValueError("Different original scoring policy or public model reference")
    paths = {
        PUBLIC: Path(original["model_paths"][PUBLIC]) / "tokenizer.json",
        DENSE: Path(dense["model_paths"][DENSE]) / "tokenizer.json",
        ALIAS: target / "tokenizer.json",
    }
    tokenizer_sha = {name: sha256(path) for name, path in paths.items()}
    if (tokenizer_sha[PUBLIC] != original["frozen_files"][PUBLIC]["tokenizer.json"]["sha256"]
            or tokenizer_sha[DENSE] != dense["same_parameter_utility"]["candidate_exact_files"]["tokenizer.json"]):
        raise ValueError("Changed frozen native tokenizer identity")
    encoders = {name: Tokenizer.from_file(str(path)) for name, path in paths.items()}
    frozen_data, baselines, proof = {}, {}, {}
    for task, n in TASKS.items():
        spec = original["datasets"][task]
        if (spec != dense["datasets"][task] or spec["documents"] != n
                or any(sha256(spec[key]["path"]) != spec[key]["sha256"] for key in ("file", "manifest"))):
            raise ValueError(f"Changed baseline MCQ corpus or manifest {task}")
        cached = {PUBLIC: check_cache(original, COMMON_CACHE, PUBLIC, task), DENSE: check_cache(dense, DENSE_CACHE, DENSE, task)}
        raw = list(read_jsonl(spec["file"]["path"]))
        labels = [(x["id"], x["label"]) for x in raw]
        if len(set(labels)) != n or len(raw) != n:
            raise ValueError("Unexpected query count or duplication")
        teacher, base_rows, old_files = cached[PUBLIC]
        detailed, dense_rows, _ = cached[DENSE]
        if (any(teacher[key] != detailed[key] for key in ("protocol", "data", "limit", "tokenizer_sha256"))
                or [(x["id"], x["label"], x["tokens"]) for x in base_rows] != [(x["id"], x["label"], x["tokens"]) for x in dense_rows]
                or sorted(labels) != sorted((x["id"], x["label"]) for x in base_rows)
                or detailed["parameters"] != teacher["parameters"]
                or teacher["protocol"]["scorer"] != sha256("src/drydistill/eval_score.py")
                or teacher["protocol"]["olmo_layer_rope"] != sha256("src/drydistill/olmo_rope.py")
                or not teacher["protocol"]["fused_cross_entropy"] or teacher["protocol"]["precision"] != "bfloat16"):
            raise ValueError(f"Unequal original item identities, labels or scoring settings: {task}")
        old_prefix = dense["same_parameter_utility"]["preflight"][task]
        tokens = audit_prefix(raw, encoders[PUBLIC], original["settings"]["context_length"])
        dense_ids = same_token_ids(raw, encoders[PUBLIC], encoders[DENSE])
        target_ids = same_token_ids(raw, encoders[PUBLIC], encoders[ALIAS])
        if (old_prefix["identical_tokenized_inputs_sha256"] != dense_ids or dense_ids != target_ids
                or old_prefix["choices_with_exact_prefix"] != tokens
                or old_prefix["teacher_rows_sha256"] != old_files[f"{task}.jsonl"]
                or old_prefix["teacher_receipt_sha256"] != old_files["collected.json"]):
            raise ValueError(f"Changed original prompts, continuations or teacher receipt {task}")
        frozen_data[task] = spec
        baselines[task] = {alias: {"source": str(root), "files": cached[alias][2], "parameters": cached[alias][0]["parameters"]}
                           for alias, root in ((PUBLIC, COMMON_CACHE), (DENSE, DENSE_CACHE))}
        proof[task] = {"items": n, "choices_with_exact_prefix": tokens, "identical_tokenized_inputs_sha256": target_ids,
                       "scoring": teacher["protocol"]}
        print("Frozen exact prompt and joined-choice IDs", task, n, tokens, flush=True)
    files = (Path(__file__), Path(transfer.__file__), Path("scripts/compression_nll.py"),
             Path("scripts/score_olmo_channel_swap_choices.py"), Path("scripts/score_olmo_context_rebalanced_choices.py"),
             Path("scripts/report_query_quality_gate.py"), Path("scripts/report_rebalanced_public_base.py"),
             Path("src/drydistill/eval_score.py"), Path("src/drydistill/eval_run.py"), Path("src/drydistill/eval_report.py"),
             Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/query_compact.py"), Path("src/drydistill/width_search.py"))
    return {"model_paths": {PUBLIC: original["model_paths"][PUBLIC], DENSE: dense["model_paths"][DENSE], ALIAS: str(target)},
            "physical_parameters": {PUBLIC: baselines["piqa"][PUBLIC]["parameters"], DENSE: baselines["piqa"][DENSE]["parameters"], ALIAS: count},
            "candidate_exact_files": expected_files, "tokenizer_files": {name: str(path) for name, path in paths.items()},
            "native_tokenizer_sha256": tokenizer_sha, "datasets": frozen_data, "settings": original["settings"],
            "gate": original["gate"], "preflight": proof, "baseline_cache": baselines,
            "receipts": {str(path): sha256(path) for path in (COMMON, DENSE_REPORT / "protocol.json", DENSE_REPORT / "quality_gate.csv",
                         transfer.LOCK, receipt_path, transfer.RECEIPTS["fused31"])},
            "scorer": {str(file): sha256(file) for file in files}, "device": args.device, "selection_questions": sum(TASKS.values()),
            "runtime": "native BF16 SDPA, plain sliding RoPE / YaRN global, shared original tokenizer, original fused CE",
            "scope": "only the existing fused31_transfer re-evaluated; public base and directional-code31 reuse exact paired native score caches"}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aggregate(args, lock):
    inputs, raw_paths, paired_rows, output, verdict = {}, {}, [], [], {}
    for task in TASKS:
        sets, files = {}, {}
        target_folder = args.report / "raw" / task
        info, scores = read_run(target_folder)
        shared_tokenizer = lock["native_tokenizer_sha256"][PUBLIC]
        if (info["protocol"] != lock["preflight"][task]["scoring"] or info["parameters"] != lock["physical_parameters"][ALIAS]
                or info["tokenizer_sha256"] != shared_tokenizer or info["source_hashes"] != lock["candidate_exact_files"]
                or info["checkpoint"] != lock["model_paths"][ALIAS] or info["alias"] != ALIAS):
            raise ValueError(f"Unexpected new scoring receipt: {task}")
        sets[ALIAS] = scores[task]
        files[ALIAS] = {"collected.json": sha256(target_folder / "collected.json"), f"{task}.jsonl": sha256(target_folder / f"{task}.jsonl")}
        for alias, meta in lock["baseline_cache"][task].items():
            source = Path(meta["source"]) / task / alias
            if any(sha256(source / name) != checksum for name, checksum in meta["files"].items()):
                raise ValueError(f"Frozen baseline cache changed: {task}/{alias}")
            history, rows = read_run(source)
            if history["data"] != info["data"] or history["protocol"] != info["protocol"]:
                raise ValueError("Changed scoring data across paired models")
            sets[alias] = rows[task]
            files[alias] = meta["files"]
        identity = lambda r: (r["id"], r["label"], r["tokens"], r["chars"])
        for current, public, dense in zip(*(sets[r] for r in (ALIAS, PUBLIC, DENSE)), strict=True):
            if identity(current) != identity(public) or identity(current) != identity(dense):
                raise ValueError(f"Different ordering, labels or target-token/character counts: {task}")
            paired_rows.append({"task": task, "id": current["id"], "label": current["label"],
                                "public_prediction": public["pred"], "dense_prediction": dense["pred"],
                                "candidate_prediction": current["pred"], "public_correct": public["correct"],
                                "dense_correct": dense["correct"], "candidate_correct": current["correct"]})
        inputs[task], raw_paths[task] = sets, files
    for alias in (PUBLIC, DENSE):
        settings, gate = lock["settings"], lock["gate"]
        rng = np.random.default_rng(settings["seed"])
        draws, task_rows = [], []
        for task, roles in inputs.items():
            candidate, reference = roles[ALIAS], roles[alias]
            first, second = ([row["correct"] for row in scores] for scores in (reference, candidate))
            changes = paired_accuracy(second, first, settings["paired_bootstrap"], rng)
            x, y = 100 * np.mean(first), 100 * np.mean(second)
            row = row_result(ALIAS, task, x, y, y - x, changes, gate["each_core_task_lower_pp"])
            row.update(items=len(candidate), changed_prediction_pct=100 * sum(a["pred"] != b["pred"] for a, b in zip(candidate, reference, strict=True)) / len(candidate),
                       correct_to_wrong=sum(x > y for x, y in zip(first, second, strict=True)),
                       wrong_to_correct=sum(x < y for x, y in zip(first, second, strict=True)), reference=alias)
            task_rows.append(row)
            draws.append(changes)
        a = np.mean([row["teacher_value"] for row in task_rows])
        b = np.mean([row["student_value"] for row in task_rows])
        macro = row_result(ALIAS, "accuracy_macro", a, b, b - a, np.stack(draws).mean(axis=0), gate["macro_accuracy_lower_pp"])
        macro.update(reference=alias, items=lock["selection_questions"])
        records = [*task_rows, macro]
        decisions = {row["task"]: row["decision"] for row in records}
        values = decisions.values()
        verdict[alias] = {"qualification": "fail" if "fail" in values else "uncertain" if "uncertain" in values else "pass",
                          "decisions": decisions, "macro_delta_pp": macro["difference"],
                          "macro_paired_ci95_pp": [macro["ci95_lower"], macro["ci95_upper"]],
                          "reference_parameters": lock["physical_parameters"][alias], "candidate_parameters": lock["physical_parameters"][ALIAS]}
        output.extend(records)
    write_csv(args.report / "quality_gate.csv", output)
    write_csv(args.report / "quality_gate_per_item.csv", paired_rows)
    save(args.report / "quality_gate_decisions.json", {"protocol_sha256": sha256(args.report / "protocol.json"),
         "comparisons": verdict, "candidate": ALIAS, "raw_sha256": raw_paths,
         "summary_sha256": sha256(args.report / "quality_gate.csv"), "paired_sha256": sha256(args.report / "quality_gate_per_item.csv")})
    print(verdict, flush=True)


@torch.inference_mode()
def evaluate(args, lock):
    target = Path(lock["model_paths"][ALIAS])
    if any(sha256(target / name) != fingerprint for name, fingerprint in lock["candidate_exact_files"].items()):
        raise ValueError("The physical transferred model or config changed after registering")
    torch.cuda.set_device(args.device)
    net = load_checkpoint(target, args.device)
    count = sum(t.numel() for t in net.parameters())
    if count != lock["physical_parameters"][ALIAS] or any(t.dtype != torch.bfloat16 for t in net.parameters()):
        raise ValueError("Normal checkpoint loader changed the registered physical BF16 budget")
    tokenizer = Tokenizer.from_file(lock["tokenizer_files"][PUBLIC])
    with olmo_layer_rope(net, enabled=True):
        for task, spec in lock["datasets"].items():
            settings = lock["preflight"][task]["scoring"]
            folder = args.report / "raw" / task
            if (folder / "collected.json").exists():
                read_run(folder)
                continue
            prepared = task_inputs(Path(spec["data"]), task, tokenizer, settings, settings, None)
            rows = score_task(net, prepared, settings["logits_chunk"], settings["fused_cross_entropy"])
            teacher_folder = COMMON_CACHE / task / PUBLIC
            ref, original = read_run(teacher_folder)
            if (len(rows) != spec["documents"] or ref["protocol"] != settings
                    or [(r["id"], r["label"], r["tokens"], r["chars"]) for r in rows]
                    != [(r["id"], r["label"], r["tokens"], r["chars"]) for r in original[task]]):
                raise ValueError(f"Output is not strictly per-item paired with the frozen benchmark: {task}")
            folder.mkdir(parents=True, exist_ok=True)
            raw = folder / f"{task}.jsonl"
            save(raw, rows, lines=True)
            save(folder / "collected.json", {"alias": ALIAS, "checkpoint": str(target), "protocol": settings, "data": ref["data"],
                 "parameters": count, "source_hashes": lock["candidate_exact_files"], "limit": None,
                 "tokenizer_sha256": lock["native_tokenizer_sha256"][PUBLIC], "native_tokenizer_sha256": lock["native_tokenizer_sha256"][ALIAS],
                 "tasks": {task: {"items": len(rows), "sha256": sha256(raw)}}})
            print("Scored", ALIAS, task, len(rows), flush=True)
    aggregate(args, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--report", default=REPORT, type=Path)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2",))
    args = parser.parse_args()
    lock = freeze(args)
    path = args.report / "protocol.json"
    if path.exists() and read_json(path) != lock:
        raise ValueError("Altered the registered fused-transfer utility study")
    if args.action == "freeze" and not path.exists():
        args.report.mkdir(parents=True, exist_ok=True)
        save(path, lock)
    elif args.action == "evaluate":
        if not path.exists():
            raise ValueError("Freeze this evaluation before any scoring")
        evaluate(args, lock)
