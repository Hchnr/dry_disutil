"""Evaluate physical native-state maps without using held-out outcomes during fitting."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import fit_olmo31_native_branch_map as fit
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json


def checkpoint(plan, role):
    if role in trial.ROLES[:2]:
        return trial.spec(plan, role)
    receipt = fit.read(fit.RECEIPT)
    verify(fit.LOCK, receipt["protocol_sha256"])
    verify(fit.SUMMARY, receipt["fit_sha256"])
    accepted = fit.read(fit.SUMMARY)
    verify(fit.LOCK, accepted["protocol_sha256"])
    if not accepted["passed"]:
        raise ValueError("No fit-admitted physical artifact")
    return receipt["models"][role]


def admission(split):
    rules = fit.checked()["planned"]
    if split == "blind":
        report = fit.REPORT / "dev_scores.json"
        decision = fit.read(report)
        verify(fit.LOCK, decision["protocol_sha256"])
        verify(fit.RECEIPT, decision["export_sha256"])
        if not decision["advance_to_blind"]:
            raise ValueError(f"Candidate failed the frozen development gate: {rules['development']}")
    return split


def result_path(split, role):
    return fit.WORK / f"{split}.{role}.json"


@torch.inference_mode()
def run(split, role, device):
    plan = trial.checked()
    admission(split)
    out = result_path(split, role)
    if out.exists():
        raise FileExistsError(out)
    if split == "dev" and role in trial.ROLES[:2]:
        raise ValueError("Use the previously archived native comparison runs")
    if split == "blind":
        trial.freeze_split(split)
    identity = checkpoint(plan, role)
    path = Path(identity["path"])
    for filename, digest in identity["shards"].items():
        verify(path / filename, digest)
    verify(path / "tokenizer.json", plan["files"][plan["tokenizer"]])
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    model = load_checkpoint(path, device)
    if sum(parameter.numel() for parameter in model.parameters()) != trial.PARAMETERS:
        raise ValueError("Evaluation did not load an equal-size physical artifact")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    cases = trial.items(plan, split, tokenizer)
    records = trial.previous.generate(model, plan, tokenizer, cases, f"{split} {role}")
    if Counter(row["id"] for row in records) != Counter(case["id"] for case, _, _ in cases):
        raise ValueError("Duplicate or missing execution")
    write_json(out, {"protocol_sha256": sha(fit.LOCK), "split_sha256": sha(trial.split_lock(split)),
                     "role": role, "shards": identity["shards"], "rows": records})
    print(split, role, dict(Counter(row["verdict"] for row in records)), sha(out), flush=True)


def load_result(plan, split, role):
    if split == "dev" and role in trial.ROLES[:2]:
        return trial.results(plan, split, role), trial.log_path(split, role)
    path = result_path(split, role)
    archive = fit.read(path)
    verify(fit.LOCK, archive["protocol_sha256"])
    verify(trial.split_lock(split), archive["split_sha256"])
    if archive["role"] != role or archive["shards"] != checkpoint(plan, role)["shards"]:
        raise ValueError("A result does not match its assigned checkpoint")
    order = trial.split_plan(split)["id"]
    if Counter(row["id"] for row in archive["rows"]) != Counter(order):
        raise ValueError("Incorrect coverage among held-out tasks")
    return {row["id"]: row for row in archive["rows"]}, path


def score(split):
    plan = trial.checked()
    admission(split)
    order = trial.split_plan(split)["id"]
    sources = {role: load_result(plan, split, role) for role in trial.ROLES}
    results = {role: [rows[key]["verdict"] == "pass" for key in order] for role, (rows, _) in sources.items()}
    values = np.array(list(results.values()), dtype=float)
    _, draws = bootstrap({"code": values}, 10_000, 20261219)
    paired = {}
    for index, role in enumerate(trial.ROLES):
        if role == "transport":
            continue
        delta = values[2] - values[index]
        sample = draws["code"][2] - draws["code"][index]
        paired[role] = {
            "net_passes": int(delta.sum()), "gained": int((delta == 1).sum()), "lost": int((delta == -1).sum()),
            "effect_pp": float(delta.mean() * 100), "ci95_pp": np.quantile(sample, [0.025, 0.975]).tolist(),
            "different_token_sequences": sum(sources["transport"][0][key]["tokens"] != sources[role][0][key]["tokens"]
                                             for key in order),
        }
    scores = {
        "protocol_sha256": sha(fit.LOCK), "export_sha256": sha(fit.RECEIPT),
        "split_sha256": sha(trial.split_lock(split)), "n": len(order),
        "raw_sha256": {role: sha(path) for role, (_, path) in sources.items()},
        "passes": {role: sum(items) for role, items in results.items()}, "paired": paired,
        "rows": [{"id": key, "verdicts": {role: data[key]["verdict"] for role, (data, _) in sources.items()}}
                 for key in order],
    }
    if split == "dev":
        scores["advance_to_blind"] = paired["fusion"]["net_passes"] >= 2 and paired["control"]["net_passes"] >= 1
    write_json(fit.REPORT / f"{split}_scores.json", scores)
    print(split, scores["passes"], paired, scores.get("advance_to_blind"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    execute = stages.add_parser("run")
    execute.add_argument("split", choices=("dev", "blind"))
    execute.add_argument("role", choices=trial.ROLES)
    execute.add_argument("device")
    stages.add_parser("score").add_argument("split", choices=("dev", "blind"))
    args = parser.parse_args()
    if args.stage == "run":
        run(args.split, args.role, args.device)
    else:
        score(args.split)
