"""Evaluate the one-row candidate on fresh authors and guard-disjoint official tasks."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_closed_loop_held as archive
from scripts import fit_olmo31_opening_readout as fit
from scripts import olmo31_cross_format_confirmation_cases as authored
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "confirmation"
WORK = fit.WORK / "confirmation"
LOCK = REPORT / "protocol.json"
READ = archive.official.READ
ROLES = ("writeback", "reverse", "math31", "code31")


def freeze():
    fit.freeze()
    b = READ(fit.BUILD)
    verify(fit.LOCK, b["protocol_sha256"])
    if not b["models"]:
        raise ValueError("No physical formatting writeback passed source admission")
    parent = archive.freeze()
    authored.freeze()
    paths = (Path(__file__), fit.LOCK, fit.BUILD, archive.LOCK, archive.ROWS, authored.LOCK, authored.CASES)
    p = {"pins": {str(q): sha(q) for q in paths}, "shape": parent["shape"], "stops": parent["stops"],
         "batch": parent["batch"], "parameters": parent["parameters"],
         "models": parent["teacher_models"] | b["models"], "opening": READ(fit.LOCK)["target"],
         "scope": "Compare all four roles on fresh authored functions. Also reevaluate both edits on the "
                  "guard-disjoint official archive, using the two matching native teacher receipts."}
    if LOCK.exists() and READ(LOCK) != p:
        raise ValueError("Confirmation protocol changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, p)
    return p


def prompts(panel):
    return READ(authored.CASES if panel == "authored" else archive.ROWS)


@torch.inference_mode()
def run(p, panel, role, device):
    spec = p["models"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    model = archive.official.BASE.common.load_model(root, device)
    if sum(w.numel() for w in model.parameters()) != p["parameters"]:
        raise ValueError("Evaluation budget changed")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    public, private = REPORT / panel / role, WORK / panel / role
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    for group, rows in prompts(panel).items():
        for i in range(0, len(rows), p["batch"]):
            name = f"{group}_{i:02d}.json"
            receipt, raw = public / name, private / name
            if receipt.exists():
                seen = READ(receipt)
                verify(LOCK, seen["protocol_sha256"])
                verify(raw, seen["sha256"])
                continue
            scored = archive.packet(model, tok, rows[i:i+p["batch"]], p, group)
            archive.fit.old.SAVE(raw, scored)
            write_json(receipt, {"protocol_sha256": sha(LOCK), "model": spec,
                                "raw": str(raw), "sha256": sha(raw)})
            key = "strict" if group.startswith("math") else "correct"
            print(panel, role, group, i, sum(q[key] for q in scored), len(scored), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *ROLES))
    cli.add_argument("--panel", choices=("authored", "official"), default="authored")
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (archive.fit.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cuda = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(cuda)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(p, args.panel, args.role, cuda)
