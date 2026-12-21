"""Rerun three fixed physical endpoints on identical canonical BF16 SDPA generation."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo3_gain_weighted_panel as flash
from scripts import eval_olmo3_qk_stagewise_sdpa as evaluator
from scripts.ifeval_run import sha, verify, write_json


REPORT = flash.REPORT / "canonical_sdpa"
WORK = flash.WORK / "canonical_sdpa"
LOCK = REPORT / "protocol.json"
ROLES = (flash.ROLE, *flash.REFERENCES)
GPUS = {flash.ROLE: 5, "interp75": 2, "kl_budget": 3}


def freeze():
    if LOCK.exists():
        plan = flash.base.read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan
    trial = flash.freeze()
    diagnostic = flash.REPORT / "flash_preflight_diagnostic.json"
    failures = [flash.REPORT / f"flash_gpu{d}_failure.log" for d in (5, 6)]
    if any("Decode verification failed" not in p.read_text() for p in failures):
        raise ValueError("Require the two repeated original Flash verification failures")
    evidence = flash.base.read(diagnostic)
    verify(flash.LOCK, evidence["protocol_sha256"])
    veto = (evidence["cached_relative"] >= evidence["threshold"] or
            evidence["stock_cached_vs_full"] < evidence["threshold"] or not evidence["step_cached_top1_equal"])
    if evidence["full_relative"] < evidence["threshold"] or not veto:
        raise ValueError("The documented supplemental preflight does not explain the veto")
    models = {}
    for role in ROLES:
        old = trial["models"][role]
        path = Path(old["path"])
        if role == "interp75":
            files = old["shards"] | {name: sha(path/name) for name in ("config.json", "tokenizer.json")}
        else:
            files = flash.base.read(Path(old["receipt"]))["files"]
        models[role] = old | {"files": files,"parameters": trial["parameters"][role]}
    dependencies = (Path(__file__), Path(evaluator.__file__), Path(flash.__file__), flash.LOCK, flash.original.CASES,
                    diagnostic, *failures, *(Path(v["receipt"]) for v in models.values()))
    plan = {k:trial[k] for k in ("parameters", "inference", "batch", "caps", "stops", "case_sha256", "sizes",
                                 "ids_sha256", "input_ids_sha256")}
    plan.update({"pins": {str(p): sha(p) for p in dependencies}, "models": models, "gpus": GPUS,
                 "scope": "After the original Flash verification veto, run all three fixed checkpoints under native "
                          "Transformers SDPA, BF16 and the layer-specific RoPE hook. Common left-padded static batches, "
                          "frozen order, greedy EOS, token caps and identical scoring. No Flash output enters the pairing."})
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def evaluate(plan, role):
    gpu = GPUS[role]
    device = torch.device(f"cuda:{gpu}")
    source_loader = evaluator.core.load_paired_parent_vocab

    def load(path, device):
        if role == "interp75":
            return flash.held.original_loader.native.load_model(plan["models"][role], device)[0]
        return source_loader(path, device)

    with (flash.base.WORK.parent/f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        cases = flash.base.read(flash.original.CASES)
        with patch.multiple(evaluator, REPORT=REPORT, WORK=WORK, LOCK=LOCK), \
                patch.object(evaluator.core, "load_paired_parent_vocab", load):
            evaluator.evaluate(plan | {"cases":cases}, role, device)
    for domain in ("math", "code"):
        path = WORK / f"{role}_{domain}.json"
        raw = flash.base.read(path)
        verify(LOCK, raw["protocol_sha256"])
        flash.held.reserved.write_private(path, raw | {"role": role,"domain": domain})
        receipt = {"protocol_sha256": sha(LOCK), "role": role,"domain": domain,"n": len(raw["rows"]),
                   "parameters": plan["parameters"][role], "raw_path": str(path),"raw_sha256": sha(path)}
        write_json(REPORT/f"{role}_{domain}_completion.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", *ROLES, "summarize"))
    args = parser.parse_args()
    plan = freeze()
    print("Frozen canonical SDPA generation", sha(LOCK), flush=True)
    if args.operation in ROLES:
        evaluate(plan, args.operation)
    elif args.operation == "summarize":
        with patch.multiple(flash, REPORT=REPORT, LOCK=LOCK), \
                patch.multiple(flash.original, REPORT=REPORT, LOCK=LOCK):
            flash.summarize(plan)
