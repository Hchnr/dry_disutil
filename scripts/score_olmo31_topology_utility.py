"""Apply the unchanged utility gates to the shared-mask and rescored Code 3.1 students."""

import argparse
import subprocess
import sys
from pathlib import Path

from scripts import score_rebalanced_fusion_utility as canonical
from scripts import transfer_olmo31_ffn128_topology as transfer
from scripts.ifeval_run import sha, verify
from scripts.math_code_readiness import read_json

REPORT = transfer.REPORT / "utility"
LOCK = REPORT / "protocol.json"
RESULT = transfer.WORK / "utility"
TASKS = canonical.TASKS


def freeze():
    transfer.freeze()
    original = read_json(canonical.REFERENCE)
    models = {"teacher": transfer.SOURCE["code31"], "transferred": transfer.ART / "code31_transfer",
              "rescored": transfer.ART / "code31_rescore"}
    witnesses = {}
    for role, folder in models.items():
        bits = {name: {"path": str(folder / name), "sha256": sha(folder / name)}
                for name in ("config.json", "tokenizer.json", "source.json", "mapping.json") if (folder / name).exists()}
        if role == "teacher":
            info = read_json(transfer.RECEIPTS["code31"])
            weights = {x["path"]: x["lfs"]["oid"] for x in info["entries"] if x["path"].endswith(".safetensors")}
        else:
            name = {"transferred": "code31_transfer", "rescored": "code31_rescore"}[role]
            info = read_json(transfer.REPORT / f"{name}.json")
            verify(transfer.LOCK, info["protocol_sha256"])
            weights = {"model.safetensors": info["weight_sha256"]}
        for filename, digest in weights.items():
            if not LOCK.exists():
                verify(folder / filename, digest)
            bits[filename] = {"path": str(folder / filename), "sha256": digest}
        witnesses[role] = bits
    scopes = {name: original["datasets"][name] for name in TASKS}
    for metadata in scopes.values():
        verify(Path(metadata["file"]["path"]), metadata["file"]["sha256"])
    proof = {"model_paths": {k: str(v) for k, v in models.items()}, "frozen_files": witnesses,
             "scorer": {str(path): sha(path) for path in (Path(__file__), *canonical.SOURCES)},
             "settings": original["settings"], "gate": original["gate"], "datasets": scopes,
             "source_topology_sha256": sha(transfer.LOCK),
             "scope": "Project's original utility gate for two compressed versions of the same Code 3.1 teacher."}
    return transfer.budget.energy.previous.seal(LOCK, proof)


def evaluate(task, device):
    locked = freeze()
    p = locked["settings"]
    args = [sys.executable, "scripts/compression_nll.py", "--task", task, "--data", str(canonical.DATA),
            "--device", device, "--context", str(p["context_length"]), "--tokens-per-batch",
            str(p["tokens_per_batch"]), "--logits-chunk", str(p["logits_chunk"]),
            "--output", str(RESULT / task), "--olmo-layer-rope", "--fused", "--models"]
    args.extend(f"{role}={path}" for role, path in locked["model_paths"].items())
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
                        "--results", str(RESULT), "--output", str(REPORT)], check=True)
    else:
        evaluate(args.action, args.device)
