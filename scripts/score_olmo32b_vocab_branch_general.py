"""Run the original 32B utility gate on the fixed shared-metric vocabulary bundle."""

import argparse
import gc
import shutil
from pathlib import Path
from unittest.mock import patch

import olmo32b_vocab_branch_metric as experiment
import score_olmo32b_quartet_quality as original
import torch
from open_olmo32b_vocab_branch import MANIFEST, load_bundle
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.olmo_rope import olmo_layer_rope

REPORT = experiment.REPORT / "original_utility"
RAW = experiment.OUT / "original_utility_rows"
FOLDER = experiment.OUT / "shared_metric"
ROLE = "vocab_shared_metric_4351"


def freeze(devices):
    source = original.REPORT / "protocol.json"
    frozen = original.load_json(source)
    bundle = original.load_json(FOLDER / MANIFEST)
    for name, checksum in frozen["scorer"].items():
        if sha256(Path(name)) != checksum:
            raise ValueError(f"Archived scorer changed: {name}")
    for task, data in frozen["datasets"].items():
        corpus = original.MAIN / "inputs" / f"{task}.jsonl"
        teacher = original.MAIN / task / "teacher"
        hashes = frozen["teacher_cache_hashes"][task]
        if (sha256(corpus) != data["file"]["sha256"] or sha256(teacher / f"{task}.jsonl") != hashes["rows_sha256"]
                or sha256(teacher / "collected.json") != hashes["collected_sha256"]):
            raise ValueError(f"A frozen evaluation input or result changed: {task}")
    plan = {k: frozen[k] for k in ("datasets", "settings", "gate", "scorer", "teacher_cache_hashes")}
    plan.update({"model_paths": {"teacher": frozen["model_paths"]["teacher"], ROLE: str(FOLDER)},
                 "parameters": {"teacher": frozen["parameters"]["teacher"], ROLE: bundle["physical_parameters"]},
                 "frozen_files": {"teacher": frozen["frozen_files"]["teacher"],
                                  ROLE: {name: {"sha256": mark} for name, mark in bundle["files"].items()}},
                 "devices": list(map(str, devices)), "split": 32, "source_protocol_sha256": sha256(source),
                 "bundle_manifest_sha256": sha256(FOLDER / MANIFEST), "runner_sha256": sha256(Path(__file__)),
                 "gate_scope": "Original utility only. Preserve the separate 32B language gate."})
    target = REPORT / "protocol.json"
    if target.exists() and original.load_json(target) != plan:
        raise ValueError("The supplemental evaluation is already frozen")
    if not target.exists():
        save(target, plan)
    return plan


@torch.inference_mode()
def run(devices):
    plan = freeze(devices)
    settings = plan["settings"]
    tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
    prepared = {task: task_inputs(original.MAIN / "inputs", task, tokenizer, settings, settings, None)
                for task in plan["datasets"]}
    with patch.object(original, "WORK", RAW):
        teacher = original.load_sharded(original.SOURCE, plan["devices"], plan["split"])
        with olmo_layer_rope(teacher):
            exact, witnesses = original.check_teacher(teacher, plan, prepared)
            for task, inputs in prepared.items():
                if exact:
                    shutil.copytree(original.MAIN / task / "teacher", RAW / task / "teacher", dirs_exist_ok=True)
                else:
                    original.collect(teacher, plan, "teacher", task, inputs)
        save(REPORT / "teacher_parity.json", {"teacher_cache_reused": exact, "witnesses": witnesses})
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        student = load_bundle(FOLDER, devices)
        with olmo_layer_rope(student):
            for task, inputs in prepared.items():
                original.collect(student, plan, ROLE, task, inputs)
    original.report_quality(argparse.Namespace(protocol=REPORT / "protocol.json", results=RAW, output=REPORT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, default=("cuda:2", "cuda:5"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.devices[0])
    torch.set_float32_matmul_precision("highest")
    run(args.devices)
