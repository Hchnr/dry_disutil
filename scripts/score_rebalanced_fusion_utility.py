"""Apply the project's original utility gate to the fixed-budget allocation arms."""

import argparse
import subprocess
import sys
from pathlib import Path

from scripts import rebalance_fused_qk_ffn as budget
from scripts.ifeval_run import sha, verify
from scripts.math_code_readiness import read_json

UTILITY = budget.REPORT / "utility"
LOCK = UTILITY / "protocol.json"
RESULTS = budget.WORK / "utility"
DATA = Path("data/eval")
REFERENCE = Path("reports/query_compact/quality_gate_protocol.json")
TASKS = ("wiki_test", "piqa", "arc_easy", "hellaswag")
SOURCES = (
    Path(__file__), Path("scripts/compression_nll.py"), Path("scripts/report_query_quality_gate.py"),
    Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py"),
    Path("src/drydistill/width_search.py"), Path("src/drydistill/query_compact.py"),
)


def freeze():
    experiment = budget.freeze()
    original = read_json(REFERENCE)
    data = read_json(DATA / "manifest.json")
    models = {"teacher": budget.energy.DENSE, "qk": budget.energy.SOURCE} | {
        role: budget.ART / role for role in budget.VARIANTS
    }
    experiment_hash = sha(budget.LOCK)
    parameter_count = experiment["parameters"]
    references = {}
    for role, folder in models.items():
        tensors = {}
        if role == "teacher":
            tensors = read_json(budget.energy.cohort.MODELS["anchor"])["shards"]
        elif role == "qk":
            identity = read_json(budget.energy.previous.FOLDER / "deployment.json")
            tensors = {"model.safetensors": identity["model_sha256"]}
        else:
            identity = read_json(budget.REPORT / f"{role}.json")
            verify(budget.LOCK, identity["protocol_sha256"])
            if identity["parameters"] != parameter_count:
                raise ValueError("Utility comparison requires the same physical parameter budget")
            tensors = {"model.safetensors": identity["weight_sha256"]}
        fingerprints = {
            p: {"path": str(folder / p), "sha256": sha(folder / p)}
            for p in ("config.json", "tokenizer.json", "source.json", "mapping.json") if (folder / p).is_file()
        }
        for name, digest in tensors.items():
            if not LOCK.exists():
                verify(folder / name, digest)
            fingerprints[name] = {"path": str(folder / name), "sha256": digest}
        references[role] = fingerprints
    settings = {k: original["settings"][k] for k in
                ("context_length", "tokens_per_batch", "logits_chunk", "paired_bootstrap", "seed")}
    datasets = {}
    for task in TASKS:
        file = DATA / f"{task}.jsonl"
        verify(file, original["datasets"][task]["file"]["sha256"])
        datasets[task] = {"documents": data[task]["items"], "file": {"path": str(file), "sha256": sha(file)}}
    plan = {"model_paths": {role: str(folder) for role, folder in models.items()}, "frozen_files": references,
            "scorer": {str(p): sha(p) for p in SOURCES}, "datasets": datasets, "settings": settings,
            "gate": original["gate"], "original_utility_protocol_sha256": sha(REFERENCE),
            "budget_protocol_sha256": experiment_hash,
            "scope": "Compare fixed-budget rebalanced students to the original dense fused checkpoint "
                     "using the original WikiText-2, PIQA, ARC-Easy, and HellaSwag data and decision settings."}
    return budget.energy.previous.seal(LOCK, plan)


def evaluate(task, device):
    plan = freeze()
    p = plan["settings"]
    args = [sys.executable, "scripts/compression_nll.py", "--fused", "--olmo-layer-rope", "--task", task,
            "--data", str(DATA), "--context", str(p["context_length"]), "--tokens-per-batch",
            str(p["tokens_per_batch"]), "--logits-chunk", str(p["logits_chunk"]), "--device", device,
            "--output", str(RESULTS / task), "--models"]
    args.extend(f"{role}={path}" for role, path in plan["model_paths"].items())
    subprocess.run(args, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report", *TASKS))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "report":
        freeze()
        subprocess.run([sys.executable, "scripts/report_query_quality_gate.py", "--protocol", str(LOCK),
                        "--results", str(RESULTS), "--output", str(UTILITY)], check=True)
    else:
        evaluate(args.action, args.device)
