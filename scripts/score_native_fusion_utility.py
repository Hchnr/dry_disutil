"""Score the original general-task gate for a stock-size fusion checkpoint."""

import argparse
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from scripts import eval_native_fusion_trajectories as study
from scripts import score_olmo31_donor_utility as utility
from scripts.ifeval_run import sha, verify
from scripts.math_code_readiness import read_json


def freeze(role):
    study.freeze()
    model = study.MODELS[role]
    candidate = model / "fusion.json"
    proof = read_json(candidate)
    cfg = read_json(utility.reference.LOCK)
    base = read_json(utility.reference.canonical.REFERENCE)
    tasks = base["gate"]["macro_tasks"]
    archives = {}
    for task in tasks:
        for root in (utility.PUBLIC, utility.reference.RESULT):
            for name in (f"{task}.jsonl", "collected.json"):
                file = root / task / "teacher" / name
                archives[str(file)] = sha(file)
    files = {}
    for name, key in (("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256")):
        file = model / name
        digest = proof["extra_files"][name] if role == "additive31" else proof[key]
        verify(file, digest)
        files[name] = {"path": str(file), "sha256": digest}
    plan = {"model_paths": {role: str(model)}, "frozen_files": {role: files}, "gate": base["gate"],
            "datasets": {task: cfg["datasets"][task] for task in tasks}, "scorer": cfg["scorer"],
            "settings": cfg["settings"], "reference_outputs": archives, "count": study.PARAMETERS,
            "sources": {str(p): sha(p) for p in (Path(__file__), candidate, study.LOCK,
                                                  utility.reference.LOCK, utility.reference.canonical.REFERENCE)},
            "parameters": "Stock-size parameter budget; common-base three-task gate and Code 3.1 reference."}
    report = study.REPORT / "utility" / role
    return study.original.budget.energy.previous.seal(report / "protocol.json", plan)


def evaluate(role, device):
    plan = freeze(role)
    out = study.WORK / "utility" / role
    model = study.MODELS[role]
    proof = read_json(model / "fusion.json")
    if role == "additive31":
        study.check_parent(model, study.arithmetic.REPORT / "control.json")
    else:
        verify(model / "model.safetensors", proof["weights_sha256"])
    cfg = plan["settings"]
    for task in plan["datasets"]:
        subprocess.run([sys.executable, "scripts/compression_nll.py", "--task", task,
                        "--data", str(utility.reference.canonical.DATA), "--device", device,
                        "--context", str(cfg["context_length"]), "--tokens-per-batch", str(cfg["tokens_per_batch"]),
                        "--logits-chunk", str(cfg["logits_chunk"]), "--output", str(out / task),
                        "--olmo-layer-rope", "--fused", "--models", f"{role}={model}"], check=True)


def report(role):
    plan = freeze(role)
    root = study.REPORT / "utility" / role
    with patch.multiple(utility, ROLE=role, RESULT=study.WORK / "utility" / role, REPORT=root,
                        LOCK=root / "protocol.json", freeze=lambda: plan):
        utility.report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("--role", choices=study.MODELS, required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "run":
        evaluate(args.role, args.device)
    else:
        report(args.role)
