"""Run the original general-quality gate on the depth-placement controls."""

import argparse
import subprocess
import sys
from pathlib import Path

from scripts import audit_olmo31_ffn_depth as depth
from scripts import report_query_quality_gate as verifier
from scripts import score_olmo31_topology_utility as previous
from scripts.ifeval_run import sha, verify
from scripts.math_code_readiness import read_json

REPORT = depth.REPORT / "utility"
LOCK = REPORT / "protocol.json"
RUN = depth.RUN / "utility"


def freeze():
    plan = depth.freeze()
    original = previous.freeze()
    paths = {"teacher": original["model_paths"]["teacher"]}
    metadata = {"teacher": original["frozen_files"]["teacher"]}
    for role in depth.ROLE_NAMES:
        receipt = depth.REPORT / f"{role}.json"
        model = read_json(receipt)
        verify(depth.LOCK, model["protocol_sha256"])
        if model["parameters"] != plan["parameters"]:
            raise ValueError(f"The physical count changed for {role}")
        folder = Path(model["path"])
        paths[role] = str(folder)
        files = {"model.safetensors": model["weight_sha256"], "config.json": model["config_sha256"],
                 "tokenizer.json": model["tokenizer_sha256"]}
        metadata[role] = {name: {"path": str(folder / name), "sha256": digest} for name, digest in files.items()}
        metadata[role][receipt.name] = {"path": str(receipt), "sha256": sha(receipt)}
    cached = {}
    for task in previous.TASKS:
        verifier.checked_runs(original, previous.RESULT, "teacher", task)
        folder = previous.RESULT / task / "teacher"
        cached[task] = {str(p): sha(p) for p in (folder / f"{task}.jsonl", folder / "collected.json")}
    proof = {"model_paths": paths, "frozen_files": metadata, "settings": original["settings"],
             "datasets": original["datasets"], "gate": original["gate"], "teacher_cache": cached,
             "scorer": original["scorer"] | {str(Path(__file__)): sha(Path(__file__))},
             "original_utility_sha256": sha(previous.LOCK), "depth_protocol_sha256": sha(depth.LOCK)}
    return depth.transfer.budget.energy.previous.seal(LOCK, proof)


def evaluate(task, device):
    plan = freeze()
    target = RUN / task
    target.mkdir(parents=True, exist_ok=True)
    teacher = (previous.RESULT / task / "teacher").resolve()
    for path, digest in plan["teacher_cache"][task].items():
        verify(Path(path), digest)
    try:
        (target / "teacher").symlink_to(teacher, target_is_directory=True)
    except FileExistsError:
        if (target / "teacher").resolve() != teacher:
            raise ValueError(f"Unexpected existing teacher cache for {task}") from None
    for role in depth.ROLE_NAMES:
        for file in plan["frozen_files"][role].values():
            verify(Path(file["path"]), file["sha256"])
    p = plan["settings"]
    args = [sys.executable, "scripts/compression_nll.py", "--task", task, "--data", str(previous.canonical.DATA),
            "--device", device, "--context", str(p["context_length"]), "--tokens-per-batch", str(p["tokens_per_batch"]),
            "--logits-chunk", str(p["logits_chunk"]), "--output", str(target), "--olmo-layer-rope", "--fused", "--models"]
    args.extend(f"{role}={path}" for role, path in plan["model_paths"].items())
    subprocess.run(args, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report", *previous.TASKS))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "report":
        freeze()
        subprocess.run([sys.executable, "scripts/report_query_quality_gate.py", "--protocol", str(LOCK),
                        "--results", str(RUN), "--output", str(REPORT)], check=True)
    else:
        evaluate(args.action, args.device)
