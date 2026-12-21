"""Evaluate a fixed same-size Math/Code swap on the original English utility questions."""

import argparse
import csv
import hashlib
import io
import json
import shutil
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from report_query_quality_gate import checked_runs
from report_query_quality_gate import run as report_quality
from score_olmo_bpe_quality import NATIVE, TEACHER_RUNS
from score_olmo_context_rebalanced_choices import COUNTS, audit_prefix
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope

MODEL = Path("/tmp/dry_disutil_20261218/math_code_channel_swap/math31-code-gated-channels")
MANIFEST = "23714b801553cc2402525c39231765e62851fd119bbf606169aea2644bea6137"
ALIAS = "math_code_channel_swap"
PARAMETERS = 7_298_011_136


def read_json(path):
    return json.loads(path.read_text())


def same_token_ids(rows, base, candidate):
    digest = hashlib.sha256()
    for start in range(0, len(rows), 256):
        part = rows[start:start + 256]
        texts = [text for r in part for text in (r["prompt"], *(r["prompt"] + c for c in r["choices"]))]
        a, b = (tokenizer.encode_batch(texts, add_special_tokens=False) for tokenizer in (base, candidate))
        for left, right in zip(a, b, strict=True):
            if left.ids != right.ids:
                raise ValueError("The candidate native tokenizer differs from the common tokenizer on a fixed raw choice")
            digest.update(json.dumps(left.ids, separators=(",", ":")).encode())
    return digest.hexdigest()


def freeze(args):
    result = args.report / "protocol.json"
    if result.exists():
        raise ValueError("The existing same-parameter utility test is frozen")
    if sha256(MODEL / "fusion.json") != MANIFEST:
        raise ValueError("Expected the exact formally registered channel-swap entity")
    manifest = read_json(MODEL / "fusion.json")
    if manifest["method"] != "math31-code-gated-channels" or manifest["total_parameters"] != PARAMETERS:
        raise ValueError("The candidate must have the exact common-base parameter count")
    files = {**manifest["extra_files"], **manifest["shards"], "fusion.json": MANIFEST}
    if any(sha256(MODEL / path) != expected for path, expected in files.items() if not path.endswith(".safetensors")):
        raise ValueError("A frozen candidate metadata or tokenizer file changed")
    native = read_json(NATIVE)
    if native["gate"]["macro_tasks"] != list(COUNTS):
        raise ValueError("The fixed original common-base MCQ task list changed")
    common_root = Path(native["model_paths"]["teacher"])
    common_path = common_root / "tokenizer.json"
    common_sha = sha256(common_path)
    if common_root != Path("data/models/olmo-base") or common_sha != native["frozen_files"]["teacher"]["tokenizer.json"]["sha256"]:
        raise ValueError("Unexpected common base or cached tokenizer")
    native["datasets"] = {task: native["datasets"][task] for task in COUNTS}
    native["model_paths"] = {"teacher": str(common_root), ALIAS: str(MODEL)}
    native["frozen_files"] = {"teacher": native["frozen_files"]["teacher"],
                              ALIAS: {name: {"sha256": digest} for name, digest in files.items()}}
    # Record the logical shared evaluator tokenizer separately from the candidate's exact native metadata.
    native["frozen_files"][ALIAS]["tokenizer.json"] = {"sha256": common_sha, "path": str(common_path)}
    native["same_parameter_utility"] = {
        "source_protocol_sha256": sha256(NATIVE), "script_sha256": sha256(__file__),
        "reporter_sha256": sha256("scripts/report_query_quality_gate.py"),
        "prefix_audit_sha256": sha256("scripts/score_olmo_context_rebalanced_choices.py"),
        "candidate_exact_files": files, "shared_tokenizer_path": str(common_path), "expected_parameters": PARAMETERS,
        "device": args.device, "qualification_scope": "original 3 MCQ accuracy limits; exact equality of physical parameter counts",
    }
    base_tokenizer = Tokenizer.from_file(str(common_path))
    candidate_tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    evidence = {}
    for task, spec in native["datasets"].items():
        cache = TEACHER_RUNS / task / "teacher"
        meta, older = checked_runs(native, TEACHER_RUNS, "teacher", task)
        if (meta["parameters"] != PARAMETERS
                or any(sha256(spec[key]["path"]) != spec[key]["sha256"] for key in ("file", "manifest"))):
            raise ValueError(f"The original teacher cache or documents differ: {task}")
        rows = list(read_jsonl(spec["file"]["path"]))
        if len(rows) != COUNTS[task] or {r["id"]: r["label"] for r in rows} != {r["id"]: r["label"] for r in older}:
            raise ValueError(f"The exact common prior dataset or labels differ: {task}")
        count = audit_prefix(rows, base_tokenizer, native["settings"]["context_length"])
        match = same_token_ids(rows, base_tokenizer, candidate_tokenizer)
        evidence[task] = {"items": len(rows), "choices_with_exact_prefix": count, "identical_tokenized_inputs_sha256": match,
                          "teacher_rows_sha256": sha256(cache / f"{task}.jsonl"),
                          "teacher_receipt_sha256": sha256(cache / "collected.json")}
        print("Identical native and common IDs for every prompt and choice", task, len(rows), count, flush=True)
    native["same_parameter_utility"]["preflight"] = evidence
    args.report.mkdir(parents=True, exist_ok=True)
    save(result, native)


@torch.inference_mode()
def evaluate(args):
    file = args.report / "protocol.json"
    native = read_json(file)
    locked = native["same_parameter_utility"]
    if (locked["device"] != args.device or locked["source_protocol_sha256"] != sha256(NATIVE)
            or locked["script_sha256"] != sha256(__file__)
            or locked["reporter_sha256"] != sha256("scripts/report_query_quality_gate.py")
            or sha256(locked["shared_tokenizer_path"]) != native["frozen_files"]["teacher"]["tokenizer.json"]["sha256"]
            or any(sha256(path) != digest for path, digest in native["scorer"].items())):
        raise ValueError("A frozen common scoring input changed")
    exact = locked["candidate_exact_files"]
    if any(sha256(MODEL / name) != expected for name, expected in exact.items()):
        raise ValueError("The formally registered candidate weight files changed")
    model = load_checkpoint(MODEL, args.device)
    tokenizer = Tokenizer.from_file(locked["shared_tokenizer_path"])
    if (sum(p.numel() for p in model.parameters()) != PARAMETERS
            or any(p.dtype != torch.bfloat16 for p in model.parameters())):
        raise ValueError("Native BF16 reloaded an unexpected physical parameter count")
    with olmo_layer_rope(model):
        for task, spec in native["datasets"].items():
            witness = locked["preflight"][task]
            cache = TEACHER_RUNS / task / "teacher"
            teacher, _ = read_run(cache)
            settings = teacher["protocol"]
            if (sha256(spec["file"]["path"]) != spec["file"]["sha256"]
                    or sha256(cache / "collected.json") != witness["teacher_receipt_sha256"]
                    or sha256(cache / f"{task}.jsonl") != witness["teacher_rows_sha256"]):
                raise ValueError(f"A frozen question or cached baseline record changed: {task}")
            target = args.results / task / ALIAS
            if (target / "collected.json").is_file():
                checked_runs(native, args.results, ALIAS, task)
                continue
            prepared = task_inputs(Path(spec["data"]), task, tokenizer, settings, settings, None)
            rows = score_task(model, prepared, settings["logits_chunk"], settings["fused_cross_entropy"])
            if len(rows) != witness["items"]:
                raise ValueError(f"Incomplete common-base utility evaluation on {task}")
            target.mkdir(parents=True, exist_ok=True)
            shutil.copytree(cache, args.results / task / "teacher", dirs_exist_ok=True)
            raw = target / f"{task}.jsonl"
            save(raw, rows, lines=True)
            save(target / "collected.json", {"protocol": settings, "tokenizer_sha256": native["frozen_files"][ALIAS]["tokenizer.json"]["sha256"],
                 "data": teacher["data"], "checkpoint": str(MODEL), "alias": ALIAS,
                 "source_hashes": {k: v for k, v in exact.items() if k != "tokenizer.json"}, "limit": None,
                 "parameters": PARAMETERS, "tasks": {task: {"items": len(rows), "sha256": sha256(raw)}}})
            print("Scored", task, len(rows), flush=True)
    finish(args, file, native)


def finish(args, file, native):
    stage = args.results / "original_reporter"
    with redirect_stdout(io.StringIO()):
        report_quality(SimpleNamespace(protocol=file, results=args.results, output=stage))
    for name in ("quality_gate.csv", "quality_gate_per_item.csv"):
        shutil.copyfile(stage / name, args.report / name)
    with (stage / "quality_gate.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    decisions = {r["task"]: r["decision"] for r in rows}
    state = "fail" if "fail" in decisions.values() else "uncertain" if "uncertain" in decisions.values() else "pass"
    save(args.report / "quality_gate_decisions.json", {ALIAS: {"parameters": PARAMETERS, "teacher_parameters": PARAMETERS,
         "qualification": state, "same_parameter_control": True, "task_decisions": decisions,
         "macro_accuracy_lower_pp": native["gate"]["macro_accuracy_lower_pp"],
         "protocol_sha256": sha256(file)}})
    print(ALIAS, state, decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--report", type=Path, default=Path("reports/delta_geometry/math_code_channel_swap_general_quality"))
    parser.add_argument("--results", type=Path, default=Path("results/ifeval_fusion/math_code_channel_swap_general_quality"))
    parser.add_argument("--device", choices=("cuda:0", "cuda:1"), default="cuda:0")
    args = parser.parse_args()
    (freeze if args.action == "freeze" else evaluate)(args)
