"""Measure the immediate parent on the already opened depth-extension cohort."""

import csv
from pathlib import Path
from unittest.mock import patch

import torch

import score_qwen15b_ffn_depth_extend as experiment
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from report_query_frontier import relative, save as csv_save

SOURCE = experiment.OUT
OUT = experiment.REPORT / "immediate_parent_diagnostic"


def run():
    previous = experiment.prior
    screen = previous.screen
    decision = experiment.read(SOURCE / "decision.json")
    if decision["passed_to_old_strict"] or decision["conditions"]["ar_ordinary"]:
        raise ValueError("This descriptive comparison follows the fixed fresh Arabic rejection")
    if (decision["protocol_sha256"] != sha256(SOURCE / "protocol.json")
            or decision["summary_sha256"] != sha256(SOURCE / "summary.csv")):
        raise ValueError("The primary locked natural result changed")
    refs = (Path(__file__), Path(screen.scorer.__file__), Path(screen.replay.__file__),
            previous.REPORT / "construction.json", previous.REPORT / "plan.json",
            SOURCE / "protocol.json", SOURCE / "decision.json", SOURCE / "summary.csv", SOURCE / "per_document.csv")
    plan = {"scope": "After the original decision, score only the exact immediate 3.041276% parent "
                     "on all 256 previously opened documents to describe the incremental quality change. "
                     "No change in candidates, protocol, primary comparison or advancement.",
            "model": experiment.read(previous.REPORT / "construction.json"),
            "source_sha256": {str(p): sha256(p) for p in refs}}
    OUT.mkdir(exist_ok=True)
    lock = OUT / "protocol.json"
    if lock.exists() and experiment.read(lock) != plan:
        raise ValueError("The fixed parent diagnostic changed")
    if not lock.exists():
        save(lock, plan)

    def check_saved(path, record):
        if experiment.read(path) != record:
            raise ValueError("The same frozen replay no longer reproduces")

    with patch.object(screen.scorer, "OUT", SOURCE), patch.object(screen.replay, "save", check_saved):
        frozen, cases, mapping = screen.replay.prepare_replay()
    if frozen["candidate"]["parameters"] >= plan["model"]["parameters"]:
        raise ValueError("The diagnostic model is not the immediate wider parent")
    with (SOURCE / "per_document.csv").open() as stream:
        data = {(r["cohort"], r["id"]): r for r in csv.DictReader(stream)}
    model = previous.native(experiment.DEVICE)
    raw, summary = [], []
    for group, docs in cases.items():
        refs = screen.scorer.score(model, docs, mapping, experiment.DEVICE)
        current = []
        for r in refs:
            source = data[group, r["id"]]
            if r["tokens"] != int(source["tokens"]) or r["rare_tokens"] != int(source["rare_tokens"]):
                raise ValueError("The diagnostic changed an input, output, or rare span")
            current.append({"id": r["id"], "tokens": r["tokens"], "nll": float(source["nll"])})
            raw.append({"cohort": group, **r, "candidate_nll": float(source["nll"]),
                        "candidate_rare_nll": float(source["rare_nll"])})
        _, point, lo, hi = relative(current, refs)
        summary.append({"cohort": group, "documents": len(current), "point_pct": point, "lower_pct": lo,
                        "upper_pct": hi})
        print("Immediate parent diagnostic", group, len(current), point, lo, hi, flush=True)
    if len(raw) != len(data) or len(raw) != 256:
        raise ValueError("The immediate comparison lost a frozen document")
    csv_save(OUT / "per_document.csv", raw)
    csv_save(OUT / "summary.csv", summary)
    save(OUT / "receipt.json", {"documents": len(raw), "protocol_sha256": sha256(lock),
                              "summary_sha256": sha256(OUT / "summary.csv"),
                              "original_rejection_still_in_effect": True})


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
