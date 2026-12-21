"""Independently score the physical 4.045168% quartet candidate on frozen general tasks."""

import argparse
import fcntl
import gc
import json
import shutil
from pathlib import Path
from time import monotonic

import torch
from report_query_quality_gate import run as report_quality
from score_olmo32b_ffn import load_variable_sharded
from score_sharded_olmo_qk import load_sharded
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope

ROOT = Path("/tmp/dry_disutil_20261218/olmo32b")
SOURCE = ROOT / "source"
OVERLAY = ROOT / "quartet_ffn_protection/overlay"
LANGUAGE = Path("reports/query_compact/32b_quartet_ffn_protection")
REFERENCE = Path("reports/query_compact/32b_diagonal_dual_general_quality/protocol.json")
REPLAY = Path("reports/query_compact/32b_diagonal_general_quality/teacher_device_replay.json")
MAIN = Path("results/olmo32b_diagonal_general_quality")
WORK = Path("results/olmo32b_quartet_general_quality")
REPORT = LANGUAGE / "general_quality"
ALIAS = "quartet_4045"
SPLIT = 41
PARAMETERS = 30_929_622_016


def load_json(path):
    return json.loads(path.read_text())


def freeze():
    original = load_json(REFERENCE)
    language = load_json(LANGUAGE / "result.json")
    build = load_json(LANGUAGE / "construction.json")
    if (not language["development"]["all_cohorts_pass"] or language["parameters"] != PARAMETERS
            or build["parameters"] != PARAMETERS or build["overlay_sha256"] != sha256(OVERLAY / "overlay.json")
            or language["protocol_sha256"] != sha256(LANGUAGE / "protocol.json")
            or build["protocol_sha256"] != language["protocol_sha256"]):
        raise ValueError("The general evaluation expects the admitted physical quartet")
    teacher = original["frozen_files"]["teacher"]
    for name, digest in teacher.items():
        if sha256(SOURCE / name) != digest["sha256"]:
            raise ValueError(f"The official dense checkpoint changed: {name}")
    for name, digest in original["scorer"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"The original general scorer changed: {name}")
    for task, info in original["datasets"].items():
        candidate = MAIN / task / "teacher"
        files = original["teacher_cache_hashes"][task]
        if (sha256(MAIN / "inputs" / f"{task}.jsonl") != info["file"]["sha256"]
                or sha256(candidate / "collected.json") != files["collected_sha256"]
                or sha256(candidate / f"{task}.jsonl") != files["rows_sha256"]):
            raise ValueError(f"The frozen general inputs or scores changed: {task}")
    plan = {key: original[key] for key in ("datasets", "settings", "gate", "selection", "scorer", "teacher_cache_hashes")}
    plan.update({
        "strategy": "One H100 and CPU staging of layers 42–64, executing native BF16 on GPU. Replay the "
                    "same original packed teacher probe for every task with the archived rotary/scoring code. "
                    "Reuse the pinned teacher cache only on exact parity. Otherwise replay all original "
                    "teacher examples before scoring the physical candidate.",
        "split": SPLIT,
        "model_paths": {"teacher": str(SOURCE), ALIAS: str(OVERLAY)},
        "parameters": {"teacher": original["parameters"]["teacher"], ALIAS: PARAMETERS},
        "frozen_files": {"teacher": teacher, ALIAS: teacher | {"overlay.json": {"sha256": build["overlay_sha256"]}}},
        "source_protocol_sha256": sha256(LANGUAGE / "protocol.json"),
        "physical_construction_sha256": sha256(LANGUAGE / "construction.json"),
        "source_general_protocol_sha256": sha256(REFERENCE),
        "replay_selection_sha256": sha256(REPLAY),
        "runner_sha256": sha256(Path(__file__)),
    })
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and load_json(lock) != plan:
        raise ValueError("The 32B general acceptance experiment has changed")
    if not lock.exists():
        save(lock, plan)
    return plan


def collect(net, plan, role, task, batches):
    folder = WORK / task / role
    folder.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    data = score_task(net, batches, plan["settings"]["logits_chunk"], True)
    info = plan["datasets"][task]
    if len(data) != info["documents"]:
        raise ValueError(f"Incomplete rows for {task}/{role}")
    raw = folder / f"{task}.jsonl"
    save(raw, data, lines=True)
    pins = {name: receipt["sha256"] for name, receipt in plan["frozen_files"][role].items()}
    protocol = plan["settings"] | {"fused_cross_entropy": True, "precision": "bfloat16",
                                  "scorer": plan["scorer"]["src/drydistill/eval_score.py"],
                                  "olmo_layer_rope": plan["scorer"]["src/drydistill/olmo_rope.py"]}
    save(folder / "collected.json", {
        "alias": role, "checkpoint": plan["model_paths"][role], "source_hashes": pins,
        "tokenizer_sha256": pins["tokenizer.json"], "parameters": plan["parameters"][role],
        "data": {task: info["file"] | {"items": info["documents"]}}, "protocol": protocol, "limit": None,
        "tasks": {task: {"items": len(data), "sha256": sha256(raw)}},
    })
    print("General quality", role, task, len(data), round(monotonic() - started, 2), flush=True)


def check_teacher(frozen_teacher, plan, prepared):
    all_equal, witnesses = True, {}
    selections = load_json(REPLAY)["tasks"]
    for task, batches in prepared.items():
        pin = selections[task]
        indices = pin["unchanged_original_packed_batch_indices"]
        fresh = {row["id"]: row for row in score_task(frozen_teacher, [batches[i] for i in indices],
                                                       plan["settings"]["logits_chunk"], True)}
        original = {row["id"]: row for row in read_jsonl(MAIN / task / "teacher" / f"{task}.jsonl")}
        ids = pin["ids"]
        if len(ids) != pin["complete_items"] or any(item not in fresh or item not in original for item in ids):
            raise ValueError(f"Cannot replay all frozen witness items for {task}")
        exact = sum(fresh[item] == original[item] for item in ids)
        all_equal &= exact == len(ids)
        witnesses[task] = {"complete_items": len(ids), "exact_full_record_items": exact,
                           "ids": ids, "original_batch_indices": indices}
        print("General quality exact teacher parity", task, exact, len(ids), flush=True)
    return all_equal, witnesses


@torch.inference_mode()
def run(device):
    start = monotonic()
    plan = freeze()
    settings = plan["settings"]
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    prepared = {task: task_inputs(MAIN / "inputs", task, tokenizer, settings, settings, None)
                for task in plan["datasets"]}
    devices = [str(device), "cpu"]
    torch.cuda.set_device(device)
    free, total = torch.cuda.mem_get_info(device)
    if free < 45 * 2**30:
        raise RuntimeError(f"Insufficient memory for the fixed single-card loading split: {free}")
    teacher = load_sharded(SOURCE, devices, SPLIT)
    if sum(p.numel() for p in teacher.parameters()) != plan["parameters"]["teacher"]:
        raise ValueError("The restored dense teacher count differs from the pinned source")
    with olmo_layer_rope(teacher):
        exact, witnesses = check_teacher(teacher, plan, prepared)
        if not exact:
            for task, batches in prepared.items():
                collect(teacher, plan, "teacher", task, batches)
    if exact:
        for task in prepared:
            shutil.copytree(MAIN / task / "teacher", WORK / task / "teacher", dirs_exist_ok=True)
            read_run(WORK / task / "teacher")
    save(REPORT / "teacher_offload_parity.json", {"teacher_cache_reused": exact, "witnesses": witnesses,
                                                "gpu": torch.cuda.get_device_name(device),
                                                "initial_free_bytes": free, "gpu_total_bytes": total,
                                                "teacher_phase_seconds": monotonic() - start})
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    student = load_variable_sharded(SOURCE, devices, SPLIT, OVERLAY)
    if sum(p.numel() for p in student.parameters()) != PARAMETERS:
        raise ValueError("Candidate's physical parameter count changed")
    with olmo_layer_rope(student):
        for task, batches in prepared.items():
            collect(student, plan, ALIAS, task, batches)
    report_quality(argparse.Namespace(protocol=REPORT / "protocol.json", results=WORK, output=REPORT))
    save(REPORT / "execution.json", {"runtime_seconds": monotonic() - start,
                                    "device": str(device), "gpu": torch.cuda.get_device_name(device),
                                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    with (ROOT.parent / f"cuda{args.device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(device)
