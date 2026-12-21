"""Compare the same attention-metric checkpoint on the existing native Wiki-40B suite."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import score_olmo_wmt_bpe as scoring
from eval_olmo_vocab_tail_attention_metric import LOCK as SOURCE_LOCK
from eval_olmo_vocab_tail_attention_metric import ROOT as SOURCE
from eval_olmo_vocab_tail_attention_metric import TARGET
from eval_olmo_vocab_tail_radius import digest, read, seal, table, verify
from olmo_bpe_weight_trim import compare
from report_query_frontier import relative

from drydistill.eval_run import save
from drydistill.olmo_vocab_tail import load_vocab_tail

ROOT = SOURCE / "multilingual"
PRIOR = SOURCE.with_name("olmo3_vocab_tail_multilingual")
LOCK = ROOT / "plan.json"


def freeze():
    plan, proof = read(PRIOR / "plan.json"), read(SOURCE / "metric.json")
    verify(SOURCE_LOCK, proof["plan_sha256"])
    checkpoint = {
        n: digest(TARGET / n) for n in ("config.json", "mapping.json", "tokenizer.json", "model.safetensors")
    }
    if (
        checkpoint["model.safetensors"] != proof["model_sha256"]
        or checkpoint["tokenizer.json"] != plan["models"]["teacher"]["files"]["tokenizer.json"]
    ):
        raise ValueError("The already-fixed same-tokenizer entity changed")
    references = [
        Path(__file__),
        SOURCE_LOCK,
        SOURCE / "metric.json",
        PRIOR / "plan.json",
        PRIOR / "paired.csv",
        PRIOR / "receipt.json",
        Path(scoring.__file__),
        Path("src/drydistill/olmo_vocab_tail.py"),
        *(Path(file["path"]) for file in plan["corpora"].values()),
    ]
    ROOT.mkdir(parents=True, exist_ok=True)
    return seal(
        LOCK,
        {
            **plan,
            "models": {
                "teacher": plan["models"]["teacher"],
                "metric": {
                    "path": str(TARGET),
                    "files": checkpoint,
                    "encoding": "native",
                    "reindexed": False,
                    "parameters": proof["parameters"],
                },
            },
            "source": "Existing 6-language native UTF-8 Wiki-40B. Locked after the metric weight is finalized. "
            "Stored teacher and physical Euclidean input student are the same-protocol controls.",
            "checksums": {str(path): digest(path) for path in references},
        },
    )


def protocol():
    plan = read(LOCK)
    for path, mark in plan["checksums"].items():
        verify(Path(path), mark)
    return plan


def run(device):
    plan = protocol()
    with patch.multiple(scoring, sha256=digest, load_checkpoint=load_vocab_tail):
        scoring.evaluate(SimpleNamespace(plan=LOCK, arm="metric", device=device), plan)


def report():
    plan = protocol()
    scored = read(ROOT / "metric.json")
    verify(LOCK, scored["plan_sha256"])
    archive = defaultdict(list)
    with (PRIOR / "paired.csv").open() as file:
        for row in csv.DictReader(file):
            if row["name"] in ("teacher", "input"):
                archive[row["locale"], row["name"]].append(
                    {
                        "id": row["id"],
                        "tokens": int(row["tokens"]),
                        "bytes": int(row["bytes"]),
                        "nll": float(row["nll"]),
                    }
                )
    summary, joined = [], []
    for lang, spec in plan["corpora"].items():
        new = sorted(scored["corpora"][lang], key=lambda row: row["id"])
        for role in ("teacher", "input"):
            old = sorted(archive[lang, role], key=lambda row: row["id"])
            expected = [(r["id"], r["tokens"], r["bytes"]) for r in old]
            if len(old) != spec["documents"] or expected != [(r["id"], r["tokens"], r["bytes"]) for r in new]:
                raise ValueError("Token count or byte evaluation changed")
            if any(r["changed"] for r in new):
                raise ValueError("A logical tokenizer result changed")
            for measure, estimator in (("bpb", compare), ("ppl", relative)):
                value, estimate, lo, hi = estimator(new, old)
                summary.append(
                    {
                        "locale": lang,
                        "reference": role,
                        "metric": measure,
                        "metric_value": value,
                        "change": estimate,
                        "lower": lo,
                        "upper": hi,
                        "documents": len(old),
                    }
                )
            joined.extend(
                {
                    "locale": lang,
                    "reference": role,
                    "id": a["id"],
                    "tokens": a["tokens"],
                    "bytes": a["bytes"],
                    "metric_nll": a["nll"],
                    "reference_nll": b["nll"],
                }
                for a, b in zip(new, old, strict=True)
            )
    table(ROOT / "summary.csv", summary)
    table(ROOT / "paired.csv", joined)
    save(
        ROOT / "receipt.json",
        {
            "plan_sha256": digest(LOCK),
            "raw_sha256": digest(ROOT / "metric.json"),
            "summary_sha256": digest(ROOT / "summary.csv"),
        },
    )
    for row in summary:
        print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run":
        run(args.device)
    else:
        report()
