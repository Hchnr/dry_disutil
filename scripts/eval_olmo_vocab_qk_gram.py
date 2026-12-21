"""Transfer the full omitted-Gram RMS repair to the same 6.146% OLMo layout."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import eval_olmo_vocab_joint_refit as scorer
import numpy as np
import olmo32b_refit_q_gram as gram
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from drydistill.eval_run import save
from drydistill.fusion_export import Weights

ROOT = scorer.ROOT.with_name("olmo3_vocab_qk_gram")
WORK = scorer.WORK.with_name(ROOT.name)
OUT = WORK / "gram_refit"
LOCK, RECEIPT = ROOT / "plan.json", ROOT / "construction.json"
FRESH = "qk_gram_c4"
SEED = 2026121985
ROLES = ("teacher", "paired_rank384", "gram_refit")
COHORTS = (*scorer.PAST, scorer.PREVIOUS_FRESH, FRESH)
RANK = 8


def freeze():
    if LOCK.is_file():
        return locked()
    previous, proof = scorer.read(scorer.PREVIOUS_LOCK), scorer.read(scorer.PREVIOUS_RECEIPT)
    scorer.verify(scorer.PREVIOUS_LOCK, proof["plan_sha256"])
    tokenizer = Tokenizer.from_file(str(scorer.SOURCE / "tokenizer.json"))
    with patch.object(scorer, "ROOT", ROOT):
        fresh, pins = scorer.frozen_c4(tokenizer)
    for row in fresh["records"]:
        row["id"] = row["id"].replace("olmo-vocab-joint-refit-", "olmo-vocab-qk-gram-")
    files = (
        Path(__file__), Path(scorer.__file__), Path(gram.__file__), scorer.PREVIOUS_LOCK, scorer.PREVIOUS_RECEIPT,
        scorer.PREVIOUS / "per_document.csv", scorer.PRIOR_LOCK, scorer.METRIC_LOCK,
        scorer.PRIOR.with_name("olmo3_vocab_tail_parent") / "plan.json", scorer.SOURCE / "tokenizer.json",
        Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/query_compact.py"),
        Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py"),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    return scorer.seal(LOCK, {
        "inputs": pins | {str(p): scorer.digest(p) for p in files}, "fresh_c4": fresh, "source": proof["sha256"],
        "teacher_files": previous["teacher_files"], "teacher_parameters": previous["physical"]["teacher"],
        "parameters": proof["parameters"], "settings": {"bootstrap": 10000, "seed": SEED},
        "gate": {"teacher_upper": 2.0, "fresh_parent_upper": 0.1}, "linear_rank": RANK,
        "rule": "Fit the full omitted Gram for every Q and K using the eight existing linear rows and one existing "
                "nonnegative diagonal row. Choose independently per matrix among old, initialized and corrected realized "
                "BF16 tails by the relative Frobenius objective with the pre-existing 32B fitter. Preserve every live row, "
                "gain, shape, input embedding and FFN. No new calibration positions or model forwards. Evaluation uses "
                "the two source checkpoints on another disjoint C4 cohort and their original scores on the six historical cohorts.",
    })


def locked():
    plan = scorer.read(LOCK)
    for path, mark in plan["inputs"].items():
        scorer.verify(Path(path), mark)
    return plan


@torch.inference_mode()
def build(device):
    plan = locked()
    for root, pins in ((scorer.TEACHER, plan["teacher_files"]), (scorer.SOURCE, plan["source"])):
        for name, mark in pins.items():
            scorer.verify(root / name, mark)
    teacher = Weights(scorer.TEACHER)
    state = load_file(scorer.SOURCE / scorer.WORD)
    config = scorer.read(scorer.SOURCE / "config.json")
    results, replaced = [], set()
    with patch.object(gram, "RANK", plan["linear_rank"]):
        for kind, name in (("q", "query"), ("k", "key")):
            for layer, proj in enumerate(config[f"compact_{name}"]):
                prefix = f"model.layers.{layer}.self_attn.{kind}"
                key, gain = prefix + "_proj.weight", prefix + "_norm.weight"
                original = teacher.tensor(key, "cpu")
                keep = torch.tensor(proj["keep"])
                drop = torch.ones(original.size(0), dtype=torch.bool)
                drop[keep] = False
                prior = state[key]
                slots = plan["linear_rank"] + 1
                if (not proj["diagonal"] or proj["rank"] != slots or not torch.equal(prior[:-slots], original[keep])
                        or bool(state[gain][drop].any())):
                    raise ValueError("Unexpected Q/K row layout or energy injection gain")
                rows = original[drop].to(device=device, dtype=torch.float32)
                tail, stats = gram.fit(rows, prior[-slots:].to(device), SEED + 2 * layer + int(kind == "k"))
                state[key][-slots:] = tail.cpu()
                replaced.add(key)
                results.append({"kind": kind, "layer": layer, "dropped": int(drop.sum()), **stats})
    count = sum(value.numel() for value in state.values()) + 2 * len(scorer.read(scorer.PREVIOUS_LOCK)["selected_ids"])
    if count != plan["parameters"]:
        raise ValueError("Parameter budget changed")
    OUT.mkdir(parents=True, exist_ok=True)
    for file in scorer.SOURCE.iterdir():
        if file.name != scorer.WORD:
            copyfile(file, OUT / file.name)
    temp = OUT / "model.partial"
    save_file(state, temp, metadata={"format": "pt"})
    temp.replace(OUT / scorer.WORD)
    with safe_open(OUT / scorer.WORD, framework="pt") as new, safe_open(scorer.SOURCE / scorer.WORD, framework="pt") as old:
        unchanged = set(old.keys()) - replaced
        if set(new.keys()) != set(old.keys()) or any(not torch.equal(new.get_tensor(k), old.get_tensor(k)) for k in unchanged):
            raise ValueError("An unplanned parameter tensor changed")
        if any(not torch.equal(new.get_tensor(k), state[k]) for k in replaced):
            raise ValueError("An RMS repair tensor changed on write")
    scorer.table(ROOT / "per_projection.csv", results)
    proof = {
        "plan_sha256": scorer.digest(LOCK), "parameters": count, "untouched_native_tensors": len(unchanged),
        "projections": len(results), "chosen_steps": {s: sum(r["chosen"] == s for r in results) for s in ("old", "initial", "refined")},
        "median_old_gram_residual": float(np.median([r["old_relative_gram_residual"] for r in results])),
        "median_new_gram_residual": float(np.median([r["chosen_relative_gram_residual"] for r in results])),
        "calibration_tokens": 0, "forward": 0, "backward": 0,
        "sha256": {name: scorer.digest(OUT / name) for name in (*plan["source"], "tokenizer.json")},
    }
    for name in (scorer.EXTRA, scorer.SECOND_PARENT, "mapping.json", "config.json"):
        if proof["sha256"][name] != plan["source"][name]:
            raise ValueError("Input embedding format or projection layout changed")
    save(RECEIPT, proof)
    print(proof, flush=True)


def evaluate(role, device):
    with patch.multiple(scorer, LOCK=LOCK, RECEIPT=RECEIPT, ROOT=ROOT, WORK=WORK, OUT=OUT, FRESH=FRESH):
        name = "joint_refit" if role == "gram_refit" else role
        scorer.evaluate(name, device)
    if role == "gram_refit":
        (WORK / "joint_refit.json").replace(WORK / "gram_refit.json")


def report():
    plan = locked()
    data = {}
    for role in ROLES:
        result = scorer.read(WORK / f"{role}.json")
        scorer.verify(LOCK, result["plan_sha256"])
        data[role] = defaultdict(list, result["records"])
    with (scorer.PREVIOUS / "per_document.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["role"] in ROLES[:2]:
                data[row["role"]][row["cohort"]].append({"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row["nll"])})
    summary = []
    for ref in ROLES[:2]:
        rng = np.random.default_rng(SEED)
        for name in COHORTS:
            result, _ = scorer.result_row(name, "gram_refit", ref, data["gram_refit"][name], data[ref][name], rng, plan)
            summary.append(result)
    scorer.table(ROOT / "summary.csv", summary)
    scorer.table(ROOT / "per_document.csv", [
        {"cohort": name, "role": role, **row}
        for role, cohorts in data.items() for name, rows in cohorts.items() for row in rows
    ])
    upper = {r["cohort"]: r["upper"] for r in summary if r["reference"] == "teacher"}
    peer = next(r["upper"] for r in summary if r["reference"] == "paired_rank384" and r["cohort"] == FRESH)
    receipt = {"plan_sha256": scorer.digest(LOCK), "teacher_upper": upper, "fresh_parent_upper": peer,
               "strict_text_pass": max(upper.values()) <= plan["gate"]["teacher_upper"] and peer <= plan["gate"]["fresh_parent_upper"],
               "raw_sha256": {role: scorer.digest(WORK / f"{role}.json") for role in ROLES}}
    save(ROOT / "decision.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "evaluate", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "build":
        build(torch.device(args.device))
    elif args.action == "evaluate":
        evaluate(args.role, args.device)
    else:
        report()
