"""Freeze native code trials for branch-conditioned repair of the full-size fusion."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_guarded_code_readout as old_guard
from scripts import eval_olmo31_sparse_branch_repair as previous
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

REPORT = old_guard.REPORT.parent / "branch_transport"
WORK = old_guard.WORK.parent / "olmo31_fusion_branch_transport"
EXPANSION = previous.REPORT.parent / "branch_supervision_expansion"
LOCK = REPORT / "protocol.json"
ROLES = ("fusion", "code", "transport", "control")
PARAMETERS = 7_298_011_136


def freeze():
    if LOCK.exists():
        return checked()
    archived = previous.read(old_guard.LOCK)["models"]
    models = {"fusion": archived["fixed_masked"], "code": archived["code31"]}
    for spec in models.values():
        spec["parameters"] = PARAMETERS
    tokenizer = Path(models["fusion"]["path"]) / "tokenizer.json"
    verify(Path(models["code"]["path"]) / "tokenizer.json", sha(tokenizer))
    sources = (
        Path(__file__), Path(previous.__file__), Path(old_guard.__file__), old_guard.LOCK, old_guard.PROBE,
        Path("scripts/audit_olmo31_compact_code_forks.py"),
        Path("scripts/eval_olmo31_fusion_independent_domains.py"),
        Path("scripts/compression_nll.py"), Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
        previous.COHORTS, tokenizer,
        *(Path(spec["path"]) / "config.json" for spec in models.values()),
    )
    planned = {
        "files": {str(path): sha(path) for path in sources},
        "models": models, "tokenizer": str(tokenizer), "stops": [100257, 100265],
        "batch": previous.BATCH, "context": previous.CONTEXT, "new_tokens": previous.CAP,
        "cohort_sources": {"seed": str(previous.COHORTS), "fit": str(EXPANSION / "cohorts_first.json"),
                           "dev": str(EXPANSION / "cohorts_first.json"), "blind": str(EXPANSION / "cohorts.json")},
        "design": {
            "anchor": "Full-size 0.75 fixed-column fusion; donor is full-size Code 3.1",
            "fit_splits": ["seed", "fit"], "min_causal_forks": 4, "first_difference_limit": 96,
            "probe": "The original fusion branch must fail and one forced code token must rescue it; "
                     "the teacher-token prefix alone must not pass. Frozen fork collection may also retain "
                     "the eight-token intervention for descriptive comparison, excluded from support.",
            "subsequent_offsets": [0, 1, 2, 4, 8, 16],
            "branch_margin": 0.125, "branch_data_ridge": 0.15, "output_margin_ridge": 0.05,
            "competing_tokens": 4, "max_hidden_relative_l2": 0.02, "max_vocab_row_relative_l2": 0.015,
            "math_shadow_max_nll": 0.005, "unchanged_math_shadow_top1_fraction": 0.98,
            "train_gate": "At least half of the causally supported first tokens must become the top choice "
                          "on frozen fit states. Sham does not participate in variant selection.",
            "method": "Map active branch margins into the span of original output rows, estimate one shared "
                      "input-state transformation with projected ridge regression, fold its effect into the "
                      "complete output matrix. Protect earlier math states and compare with a rotated update "
                      "with comparable realized BF16 dose.",
            "blind": "Eligibility and dose fixed from fit and protected mathematics states. Report independent "
                     "code dev before any official tests. Advance only if gain over fusion is positive and "
                     "beats random direction on dev, then assess blind and original tasks with same weights.",
        },
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, planned)
    print("frozen", sha(LOCK), flush=True)
    return planned


def checked():
    plan = previous.read(LOCK)
    for path, digest in plan["files"].items():
        verify(Path(path), digest)
    return plan


def split_lock(split):
    return REPORT / f"{split}_protocol.json"


def freeze_split(split):
    plan = checked()
    lock = split_lock(split)
    if lock.exists():
        return split_plan(split)
    path = Path(plan["cohort_sources"][split])
    data = previous.read(path)
    cases = data["fit" if split == "seed" else split]
    minimum = {"seed": 96, "fit": 192, "dev": 64, "blind": 64}[split]
    if len(cases) < minimum:
        raise ValueError(f"{split} has {len(cases)} cases, expected at least {minimum}")
    excluded_splits = {"seed": (), "fit": ("seed",), "dev": ("seed", "fit"),
                       "blind": ("seed", "fit", "dev")}[split]
    excluded = [previous.read(split_lock(label)) for label in excluded_splits]
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    for case in cases:
        digest = hashlib.sha256(case["prompt"].encode()).hexdigest()
        if digest != case["prompt_sha256"] or check(case["reference"], case["tests"]) != "pass":
            raise ValueError(f"Unverified prompt or reference {case['id']}")
        if len(tokenizer.encode(case["prompt"], add_special_tokens=False).ids) + plan["new_tokens"] > plan["context"]:
            raise ValueError(f"With context budget exceeded for {case['id']}")
    values = {field: [case[field] for case in cases] for field in ("id", "prompt_sha256")}
    for field, rows in values.items():
        if len(set(rows)) != len(cases) or any(set(rows) & set(other[field]) for other in excluded):
            raise ValueError(f"Duplicated {field} in {split}")
    receipt = {
        "source": str(path), "source_sha256": sha(path), "protocol_sha256": sha(LOCK),
        "split": split, "excluded_splits_sha256": {key: sha(split_lock(key)) for key in excluded_splits},
        **values,
    }
    write_json(lock, receipt)
    print("split", split, len(cases), sha(lock), flush=True)
    return receipt


def split_plan(split):
    receipt = previous.read(split_lock(split))
    verify(LOCK, receipt["protocol_sha256"])
    verify(Path(receipt["source"]), receipt["source_sha256"])
    for label, digest in receipt["excluded_splits_sha256"].items():
        verify(split_lock(label), digest)
    return receipt


def items(plan, split, tokenizer):
    receipt = split_plan(split)
    cases = previous.read(Path(receipt["source"]))["fit" if split == "seed" else split]
    return [(case, tokenizer.encode(case["prompt"], add_special_tokens=False).ids, plan["new_tokens"])
            for case in cases]


def spec(plan, role):
    if role in plan["models"]:
        return plan["models"][role]
    exported = previous.read(REPORT / "checkpoints.json")
    verify(LOCK, exported["protocol_sha256"])
    verify(REPORT / "transport_fit.json", exported["fit_sha256"])
    return exported["models"][role]


def model_for(plan, role, device):
    entry = spec(plan, role)
    path = Path(entry["path"])
    for name, digest in entry["shards"].items():
        verify(path / name, digest)
    verify(path / "tokenizer.json", plan["files"][plan["tokenizer"]])
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    model = load_checkpoint(path, device)
    if sum(parameter.numel() for parameter in model.parameters()) != PARAMETERS:
        raise ValueError("Not an equal-parameter physical artifact")
    return model


def log_path(split, role):
    return WORK / f"{split}_{role}.json"


@torch.inference_mode()
def run(split, role, device):
    plan = checked()
    out = log_path(split, role)
    if out.exists():
        raise FileExistsError(out)
    if split in plan["design"]["fit_splits"] and role not in ROLES[:2]:
        raise ValueError("Training paths cannot score candidates")
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    entries = items(plan, split, tokenizer)
    model = model_for(plan, role, device)
    rows = previous.generate(model, plan, tokenizer, entries, f"{split} {role}")
    if Counter(row["id"] for row in rows) != Counter(case["id"] for case, _, _ in entries):
        raise ValueError("Missing or duplicate scored problems")
    result = {
        "protocol_sha256": sha(LOCK), "split_sha256": sha(split_lock(split)),
        "shards": spec(plan, role)["shards"], "prompt_tokens": sum(len(ids) for _, ids, _ in entries),
        "generated_tokens": sum(len(row["tokens"]) for row in rows), "rows": rows,
    }
    write_json(out, result)
    print(split, role, dict(Counter(row["verdict"] for row in rows)), sha(out), flush=True)


def results(plan, split, role):
    artifact = previous.read(log_path(split, role))
    verify(LOCK, artifact["protocol_sha256"])
    verify(split_lock(split), artifact["split_sha256"])
    if artifact["shards"] != spec(plan, role)["shards"]:
        raise ValueError("Run used an unregistered checkpoint")
    rows = {row["id"]: row for row in artifact["rows"]}
    if len(rows) != len(artifact["rows"]) or set(rows) != set(split_plan(split)["id"]):
        raise ValueError("Run coverage differs from the proposal")
    return rows


def score(split):
    plan = checked()
    order = split_plan(split)["id"]
    predictions = {role: results(plan, split, role) for role in ROLES}
    passes = np.array([[predictions[role][key]["verdict"] == "pass" for key in order]
                       for role in ROLES], dtype=float)
    means, draws = bootstrap({"code": passes}, 10_000, 20261219)
    comparisons = {}
    for index, role in enumerate(ROLES):
        if role == "transport":
            continue
        differences = passes[2] - passes[index]
        comparisons[role] = {
            "difference_pp": float(means["code"][2] - means["code"][index]),
            "ci95_pp": np.quantile(draws["code"][2] - draws["code"][index], [0.025, 0.975]).tolist(),
            "gained": int((differences == 1).sum()), "lost": int((differences == -1).sum()),
            "changed_token_sequences": sum(predictions["transport"][key]["tokens"] != predictions[role][key]["tokens"]
                                           for key in order),
        }
    report = {
        "protocol_sha256": sha(LOCK), "split_sha256": sha(split_lock(split)), "n": len(order),
        "raw_sha256": {role: sha(log_path(split, role)) for role in ROLES},
        "passes": dict(zip(ROLES, passes.sum(axis=1).astype(int).tolist(), strict=True)), "paired": comparisons,
        "rows": {key: {role: predictions[role][key]["verdict"] for role in ROLES} for key in order},
    }
    write_json(REPORT / f"{split}_scores.json", report)
    print(split, report["passes"], comparisons, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("freeze")
    splits = ("seed", "fit", "dev", "blind")
    actions.add_parser("split").add_argument("split", choices=splits)
    run_parser = actions.add_parser("run")
    run_parser.add_argument("split", choices=splits)
    run_parser.add_argument("role", choices=ROLES)
    run_parser.add_argument("device")
    actions.add_parser("score").add_argument("split", choices=("dev", "blind"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "split":
        freeze_split(args.split)
    elif args.action == "run":
        run(args.split, args.role, args.device)
    else:
        score(args.split)


if __name__ == "__main__":
    main()
