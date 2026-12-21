"""Run the original 14,256-task utility gate for the sole admitted blend."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from scripts import olmo3_align_think_blend_vocab as blend
from scripts import score_olmo31_donor_utility as original

io, trial = blend.io, blend.trial
REPORT = blend.base.REPORT / "admitted_original_utility"
WORK = blend.base.WORK / "admitted_original_utility"
LOCK = REPORT / "protocol.json"
ROLE = "admitted_student"


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        for one in (p["sources"], p["reference_outputs"]):
            for path, sha in one.items():
                io.verify(path, sha)
        return p
    selection_path = blend.base.REPORT / "reserved_admission.json"
    selection = trial.read(selection_path)
    case = selection["exposed_options"][selection["selected"]]
    receipt_path = Path(case["receipt"])
    receipt = trial.read(receipt_path)
    io.verify(blend.LOCK, receipt["protocol_sha256"])
    model = Path(receipt["model"]["path"])
    reference = original.reference
    control = trial.read(reference.LOCK)
    public = trial.read(reference.canonical.REFERENCE)
    tasks = public["gate"]["macro_tasks"]
    datasets = {d: control["datasets"][d] for d in tasks}
    if sum(q["documents"] for q in datasets.values()) != 14256:
        raise ValueError("The original 14,256 prompts changed")
    hashes = {str(p): io.sha(p) for task in tasks for root in (original.PUBLIC, reference.RESULT)
              for p in (root/task/"teacher"/f"{task}.jsonl", root/task/"teacher"/"collected.json")}
    files = {k: {"path": str(model/k), "sha256": io.sha(model/k)} for k in ("config.json", "tokenizer.json")}
    pins = (Path(__file__), selection_path, receipt_path, blend.LOCK, reference.LOCK, reference.canonical.REFERENCE)
    p = {"sources": {str(f): io.sha(f) for f in pins}, "reference_outputs": hashes,
         "model_paths": {ROLE: str(model)}, "frozen_files": {ROLE: files}, "weights": receipt["model"]["shards"],
         "count": receipt["parameters"], "datasets": datasets, "scorer": control["scorer"],
         "settings": control["settings"], "gate": public["gate"], "selected": selection["selected"],
         "scope": "No model choice uses these scores. Pair the one fixed selected BF16 student with the prior "
         "public-base and Code3.1 references under the original three-task tokenization and decision gate."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, p)
    return p


def run(p, gpu):
    model = Path(p["model_paths"][ROLE])
    for name, digest in p["weights"].items():
        io.verify(model / name, digest)
    cfg = p["settings"]
    with (blend.base.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for d in p["datasets"]:
            if (WORK/d/ROLE/"collected.json").exists():
                original.gate.checked_runs(p, WORK, ROLE, d)
                continue
            args = [sys.executable, "scripts/compression_nll.py", "--task", d, "--data", str(original.reference.canonical.DATA),
                    "--device", f"cuda:{gpu}", "--context", str(cfg["context_length"]), "--tokens-per-batch",
                    str(cfg["tokens_per_batch"]), "--logits-chunk", str(cfg["logits_chunk"]), "--output", str(WORK/d),
                    "--olmo-layer-rope", "--fused", "--models", f"{ROLE}={model}"]
            subprocess.run(args, check=True)
        with patch.multiple(original, REPORT=REPORT, RESULT=WORK, ROLE=ROLE, LOCK=LOCK, freeze=lambda: p):
            original.report()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=2)
    cli.add_argument("--freeze-only", action="store_true")
    args = cli.parse_args()
    plan = freeze()
    print("fixed general utility", io.sha(LOCK), plan["selected"], flush=True)
    if not args.freeze_only:
        run(plan, args.gpu)
