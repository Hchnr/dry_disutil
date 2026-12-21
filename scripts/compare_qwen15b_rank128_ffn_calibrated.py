"""Replay the same-width zero-data Qwen on the new calibrated-capacity sample."""

import csv
from pathlib import Path
from unittest.mock import patch

import torch

import replay_qwen15b_packed_tail_natural as replay
import score_qwen15b_packed_tail_natural as scoring
import score_qwen15b_rank128_ffn_calibrated as calibrated
import score_qwen15b_rank128_ffn_capacity as zero_data
from report_query_frontier import relative, save as csv_save
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

OUT = calibrated.REPORT / "matched_zero_data_diagnostic"


@torch.inference_mode()
def run():
    source = calibrated.OUT
    decision = read(source / "decision.json")
    if (sha256(source / "protocol.json") != decision["protocol_sha256"]
            or sha256(source / "summary.csv") != decision["summary_sha256"]):
        raise ValueError("Fresh-screen artifacts have changed")
    old = read(zero_data.REPORT / "construction.json")
    new = read(calibrated.REPORT / "construction.json")
    for entity in (old, new):
        check_files(Path(entity["path"]), entity["files"])
    if (new["parameters"] != old["parameters"]
            or new["files"]["vocabulary.safetensors"] != old["files"]["vocabulary.safetensors"]
            or new["files"]["tokenizer.json"] != old["files"]["tokenizer.json"]
            or new["files"]["config.json"] != old["files"]["config.json"]):
        raise ValueError("The supplement must retain exact budget, widths, tokenizer and vocabulary")
    sources = (Path(__file__), Path(calibrated.__file__), Path(zero_data.__file__), Path(scoring.__file__), Path(replay.__file__),
               zero_data.REPORT / "construction.json", calibrated.REPORT / "construction.json",
               source / "decision.json", source / "summary.csv", source / "per_document.csv", source / "protocol.json")
    rule = {"zero_data_same_width": old, "calibrated_same_width": new,
            "sources": {str(path): sha256(path) for path in sources},
            "scope": "Supplemental BF16 replay after opening only the new primary. "
                     "Reuse its identical full-softmax inputs and calibrated per-document scores. "
                     "The primary promotion result is unchanged."}
    OUT.mkdir(exist_ok=True)
    lock = OUT / "protocol.json"
    if lock.exists() and read(lock) != rule:
        raise ValueError("Same-width supplemental setup changed")
    if not lock.exists():
        save(lock, rule)
    with patch.object(scoring, "OUT", source), patch.object(replay, "save", lambda *args: None):
        _, tasks, mapping = replay.prepare_replay()
    with (source / "per_document.csv").open() as stream:
        primary = {(row["cohort"], row["id"]): row for row in csv.DictReader(stream)}
    zero = zero_data.load_native(calibrated.DEVICE)
    paired = []
    for coast, docs in tasks.items():
        rows = scoring.score(zero, docs, mapping, calibrated.DEVICE)
        for row in rows:
            current = primary[coast, row["id"]]
            if any(int(current[field]) != row[field] for field in ("tokens", "rare_tokens")):
                raise ValueError("The exact same predeclared positions were not evaluated")
            paired.append({"cohort": coast, **row, "calibrated_nll": float(current["nll"]),
                           "calibrated_rare_nll": float(current["rare_nll"]),
                           "anchor_nll": float(current[calibrated.screen.BASE + "_nll"]),
                           "anchor_rare_nll": float(current[calibrated.screen.BASE + "_rare_nll"])})
        print("Scored fixed zero-data same width", coast, len(rows), flush=True)
    if len(paired) != len(primary):
        raise ValueError("One or more frozen pairs are missing")
    summary = []
    for group in (*tasks, "pooled_exposed"):
        selected = [row for row in paired if row["cohort"] == group or (
            group == "pooled_exposed" and row["cohort"].endswith("_exposed"))]
        for view, kind in (("whole_document", ""), ("real_tail", "rare_")):
            rows = [row for row in selected if row[kind + "tokens"]]
            if not rows:
                continue

            def score_table(prefix):
                return [{"id": row["id"], "tokens": row[kind + "tokens"], "nll": row[prefix + kind + "nll"]} for row in rows]

            for contrast, left, right in (("calibrated_vs_zero_data_same_width", "calibrated_", ""),
                                           ("zero_data_vs_qualified_rank128", "", "anchor_")):
                _, point, lo, hi = relative(score_table(left), score_table(right))
                summary.append({"cohort": group, "view": view, "contrast": contrast, "documents": len(rows),
                                "targets": sum(row[kind + "tokens"] for row in rows),
                                "relative_pct": point, "lower_pct": lo, "upper_pct": hi})
    csv_save(OUT / "summary.csv", summary)
    csv_save(OUT / "per_document.csv", paired)
    save(OUT / "receipt.json", {"protocol_sha256": sha256(lock), "summary_sha256": sha256(OUT / "summary.csv"),
                               "per_document_sha256": sha256(OUT / "per_document.csv"), "paired_documents": len(paired)})


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
