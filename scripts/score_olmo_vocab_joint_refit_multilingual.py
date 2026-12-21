"""Score both fixed 6.146% artifacts on the native six-language Wiki-40B suite."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import score_olmo_wmt_bpe as scorer
from eval_olmo_vocab_joint_refit import LOCK as JOINT_LOCK
from eval_olmo_vocab_joint_refit import OUT as JOINT
from eval_olmo_vocab_joint_refit import (
    PREVIOUS_LOCK,
    PREVIOUS_RECEIPT,
    RECEIPT,
    SOURCE,
    digest,
    read,
    seal,
    table,
    verify,
)
from eval_olmo_vocab_joint_refit import ROOT as JOINT_ROOT
from olmo_bpe_weight_trim import compare
from report_query_frontier import relative

from drydistill.eval_run import save
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab

ROOT = JOINT_ROOT / "multilingual"
BASE = JOINT_ROOT.with_name("olmo3_vocab_tail_multilingual")
LOCK = ROOT / "plan.json"
ROLES = ("paired_rank384", "joint_refit")


def freeze():
    if LOCK.is_file():
        return locked()
    plan = read(BASE / "plan.json")
    files = dict(plan["checksums"])
    models = {"teacher": plan["models"]["teacher"]}
    for role, checkpoint, parent_lock, receipt in (
        (ROLES[0], SOURCE, PREVIOUS_LOCK, PREVIOUS_RECEIPT), (ROLES[1], JOINT, JOINT_LOCK, RECEIPT),
    ):
        proof = read(receipt)
        verify(parent_lock, proof["plan_sha256"])
        token_hash = models["teacher"]["files"]["tokenizer.json"]
        payload = proof["sha256"] | {"tokenizer.json": token_hash}
        for name, mark in payload.items():
            verify(checkpoint / name, mark)
        models[role] = {"path": str(checkpoint), "files": payload, "encoding": "native", "reindexed": False,
                        "parameters": proof["parameters"]}
        files.update({str(path): digest(path) for path in (parent_lock, receipt)})
    references = (
        Path(__file__), BASE / "plan.json", BASE / "paired.csv", BASE / "receipt.json", Path(scorer.__file__),
        Path("src/drydistill/olmo_vocab_paired_parent.py"),
    )
    files.update({str(path): digest(path) for path in references})
    ROOT.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {
        **plan, "models": models, "checksums": files, "bpb_teacher_upper": 2.0,
        "source": "Frozen six-language Wiki-40B with archived native-BF16 teacher and real rescoring of both candidates.",
    })


def locked():
    plan = read(LOCK)
    for path, mark in plan["checksums"].items():
        verify(Path(path), mark)
    return plan


def evaluate(role, device):
    plan = locked()
    with patch.multiple(scorer, sha256=digest, load_checkpoint=load_paired_parent_vocab):
        scorer.evaluate(SimpleNamespace(plan=LOCK, arm=role, device=device), plan)


def report():
    plan = locked()
    cohorts = {}
    for role in ROLES:
        run = read(ROOT / f"{role}.json")
        verify(LOCK, run["plan_sha256"])
        cohorts[role] = run["corpora"]
    teacher = defaultdict(list)
    with (BASE / "paired.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["name"] == "teacher":
                teacher[row["locale"]].append({"id": row["id"], "nll": float(row["nll"]),
                                                "tokens": int(row["tokens"]), "bytes": int(row["bytes"])})
    cohorts["teacher"] = teacher
    results = []
    for role, reference in ((ROLES[0], "teacher"), (ROLES[1], "teacher"), (ROLES[1], ROLES[0])):
        for locale, spec in plan["corpora"].items():
            a, b = [sorted(cohorts[k][locale], key=lambda r: r["id"]) for k in (role, reference)]
            keys = ("id", "tokens", "bytes")
            if len(a) != spec["documents"] or any(
                tuple(x[key] for key in keys) != tuple(y[key] for key in keys) for x, y in zip(a, b, strict=True)
            ) or any(r.get("changed", False) for r in a + b):
                raise ValueError("Native same-tokenizer comparison changed its inputs")
            for metric, estimator in (("bpb", compare), ("ppl", relative)):
                absolute, point, low, high = estimator(a, b)
                results.append({"locale": locale, "role": role, "reference": reference, "metric": metric,
                                "absolute": absolute, "relative": point, "lower": low, "upper": high})
    table(ROOT / "summary.csv", results)
    upper = {role: {r["locale"]: r["upper"] for r in results if r["role"] == role and r["reference"] == "teacher"
                    and r["metric"] == "bpb"} for role in ROLES}
    result = {
        "plan_sha256": digest(LOCK), "teacher_bpb_upper": upper,
        "strict_six_languages_pass": {role: max(group.values()) <= plan["bpb_teacher_upper"] for role, group in upper.items()},
        "raw_sha256": {role: digest(ROOT / f"{role}.json") for role in ROLES},
    }
    save(ROOT / "decision.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "evaluate":
        evaluate(args.role, args.device)
    else:
        report()
