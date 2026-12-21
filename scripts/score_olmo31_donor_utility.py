"""Pair the stock-size donor checkpoint with the original general-task references."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from drydistill.eval_report import paired_accuracy
from scripts import eval_olmo31_donor_only as donor
from scripts import report_query_quality_gate as gate
from scripts import score_olmo31_topology_utility as reference
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_rebalanced_public_base import interval, matching_inputs

REPORT = donor.REPORT / "utility"
LOCK = REPORT / "protocol.json"
RESULT = donor.RUN / "utility"
PUBLIC = Path("results/query_quality_gate")
ROLE = donor.NAME


def freeze():
    donor.freeze()
    built = read_json(donor.RECEIPT)
    verify(donor.LOCK, built["protocol_sha256"])
    model = Path(built["path"])
    plan = read_json(reference.LOCK)
    public = read_json(reference.canonical.REFERENCE)
    names = public["gate"]["macro_tasks"]
    caches = {}
    for task in names:
        for role, root in (("public_base", PUBLIC), ("code31", reference.RESULT)):
            cache = root / task / "teacher"
            caches[str(cache / f"{task}.jsonl")] = sha(cache / f"{task}.jsonl")
            caches[str(cache / "collected.json")] = sha(cache / "collected.json")
    fingerprints = {}
    for name, key in (("config.json", "native_config_sha256"), ("tokenizer.json", "tokenizer_sha256")):
        verify(model / name, built[key])
        fingerprints[name] = {"path": str(model / name), "sha256": built[key]}
    proof = {"model_paths": {ROLE: str(model)}, "frozen_files": {ROLE: fingerprints},
             "datasets": {task: plan["datasets"][task] for task in names}, "scorer": plan["scorer"],
             "settings": plan["settings"], "gate": public["gate"], "checkpoint_sha256": built["weights_sha256"],
             "sources": {str(p): sha(p) for p in (Path(__file__), donor.RECEIPT, donor.LOCK, reference.LOCK,
                                                  reference.canonical.REFERENCE)}, "reference_outputs": caches,
             "count": built["parameters"], "scope": "Original public-base general tasks at stock parameter count. "
                      "Preserve the same prompts and paired gate; also report comparison to Code 3.1."}
    return donor.sweep.topology.budget.energy.previous.seal(LOCK, proof)


def evaluate(device):
    plan = freeze()
    verify(Path(plan["model_paths"][ROLE]) / "model.safetensors", plan["checkpoint_sha256"])
    p = plan["settings"]
    for task in plan["datasets"]:
        subprocess.run([sys.executable, "scripts/compression_nll.py", "--task", task,
                        "--data", str(reference.canonical.DATA), "--device", device,
                        "--context", str(p["context_length"]), "--tokens-per-batch", str(p["tokens_per_batch"]),
                        "--logits-chunk", str(p["logits_chunk"]), "--output", str(RESULT / task),
                        "--olmo-layer-rope", "--fused", "--models", f"{ROLE}={plan['model_paths'][ROLE]}"], check=True)


def report():
    plan = freeze()
    p = plan["settings"]
    for file, digest in plan["reference_outputs"].items():
        verify(Path(file), digest)
    references = {"public_base": (read_json(reference.canonical.REFERENCE), PUBLIC),
                  "code31": (read_json(reference.LOCK), reference.RESULT)}
    tok = Tokenizer.from_file(plan["frozen_files"][ROLE]["tokenizer.json"]["path"])
    values = {}
    for name, (baseline, root) in references.items():
        original = Tokenizer.from_file(baseline["frozen_files"]["teacher"]["tokenizer.json"]["path"])
        rng = np.random.default_rng(p["seed"])
        view, draws = {}, []
        for task, source in plan["datasets"].items():
            matches = matching_inputs(Path(source["file"]["path"]), (original, tok))
            config, rows = gate.checked_runs(plan, RESULT, ROLE, task)
            before, base = gate.checked_runs(baseline, root, "teacher", task)
            if (before["protocol"] != config["protocol"] or config["parameters"] != plan["count"]
                    or [(x["id"], x["label"]) for x in base] != [(x["id"], x["label"]) for x in rows]):
                raise ValueError(f"Unpaired or mismatched utility task {name}/{task}")
            x = np.asarray([r["correct"] for r in rows], dtype=np.int8)
            y = np.asarray([r["correct"] for r in base], dtype=np.int8)
            d = paired_accuracy(x, y, p["paired_bootstrap"], rng)
            view[task] = interval(d, plan["gate"]["each_core_task_lower_pp"], 100 * (x - y).mean()) | {
                "count": len(rows), "matched_prompt_choice_encodings": matches,
                "raw_sha256": sha(RESULT / task / ROLE / f"{task}.jsonl")}
            draws.append(d)
        view["macro"] = interval(np.stack(draws).mean(0), plan["gate"]["macro_accuracy_lower_pp"],
                                 np.mean([r["delta_pp"] for r in view.values()]))
        values[name] = view
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "results": values})
    print(values, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "run":
        evaluate(args.device)
    else:
        report()
