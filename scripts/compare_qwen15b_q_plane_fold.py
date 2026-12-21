"""Same-sample diagnostic of the already frozen uncorrected and folded Qwen queries."""

import csv
from pathlib import Path
from unittest.mock import patch

import torch

import replay_qwen15b_packed_tail_natural as replay
import score_qwen15b_packed_tail_natural as scorer
import score_qwen15b_q_plane_fold as folded
import score_qwen15b_q_planes as original
from report_query_frontier import relative, save as csv_save
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

OUT = folded.REPORT / "matched_uncorrected_query"


@torch.inference_mode()
def run():
    source = folded.OUT
    decision = read(source / "decision.json")
    if (decision["passed_to_old_strict"] or decision["summary_sha256"] != sha256(source / "summary.csv")
            or decision["protocol_sha256"] != sha256(source / "protocol.json")):
        raise ValueError("The original independent rejection must remain intact")
    old = read(original.REPORT / "construction.json")
    new = read(folded.REPORT / "construction.json")
    if old["parameters"] != new["parameters"] or any(
            old["files"][key] != new["files"][key] for key in old["files"] if key != "model.safetensors"):
        raise ValueError("The post-hoc diagnostic requires identical budget and physical mask")
    inputs = (Path(__file__), Path(original.__file__), Path(folded.__file__), Path(scorer.__file__),
              Path(replay.__file__), original.REPORT / "construction.json", folded.REPORT / "construction.json",
              source / "protocol.json", source / "per_document.csv", source / "summary.csv", source / "decision.json")
    rule = {"sources": {str(p): sha256(p) for p in inputs}, "uncorrected_fixed_candidate": old, "folded_fixed_candidate": new,
            "scope": "Supplemental direct pairing after the independent gate. No newly fitted model, no admissibility changes."}
    OUT.mkdir(exist_ok=True)
    lock = OUT / "protocol.json"
    if lock.exists() and read(lock) != rule:
        raise ValueError("Frozen matched diagnostic changed")
    if not lock.exists():
        save(lock, rule)
    with patch.object(scorer, "OUT", source), patch.object(replay, "save", lambda *args: None):
        _, cases, mapping = replay.prepare_replay()
    with (source / "per_document.csv").open() as stream:
        observed = {(row["cohort"], row["id"]): row for row in csv.DictReader(stream)}
    baseline = original.native(folded.DEVICE)
    raw = []
    for cohort, docs in cases.items():
        recorded = scorer.score(baseline, docs, mapping, folded.DEVICE)
        for row in recorded:
            comparison = observed[cohort, row["id"]]
            if any(row[field] != int(comparison[field]) for field in ("tokens", "rare_tokens")):
                raise ValueError("The frozen comparator did not score the same exact document positions")
            raw.append({"cohort": cohort, **row, "folded_nll": float(comparison["nll"]),
                        "folded_rare_nll": float(comparison["rare_nll"]), "anchor_nll": float(comparison[folded.screen.BASE + "_nll"]),
                        "anchor_rare_nll": float(comparison[folded.screen.BASE + "_rare_nll"])})
        print("Matched uncorrected same-mask query BF16", cohort, len(recorded), flush=True)
    if len(raw) != len(observed):
        raise ValueError("The post-hoc replay did not include every tracked document")
    summary = []
    for group in (*cases, "pooled_exposed"):
        selected = [row for row in raw if row["cohort"] == group or
                    (group == "pooled_exposed" and row["cohort"].endswith("_exposed"))]
        for view, field in (("whole_document", ""), ("actual_tail", "rare_")):
            rows = [r for r in selected if r[field + "tokens"]]
            if not rows:
                continue

            def values(prefix):
                return [{"id": r["id"], "tokens": r[field + "tokens"], "nll": r[prefix + field + "nll"]} for r in rows]

            for contrast, numerator, denominator in (("folded_vs_uncorrected_query", "folded_", ""),
                                                       ("uncorrected_vs_qualified_rank128", "", "anchor_")):
                _, change, lo, hi = relative(values(numerator), values(denominator))
                summary.append({"cohort": group, "view": view, "contrast": contrast, "documents": len(rows),
                                "positions": sum(r[field+"tokens"] for r in rows), "relative_pct": change,
                                "lower_pct": lo, "upper_pct": hi})
    csv_save(OUT / "summary.csv", summary)
    csv_save(OUT / "per_document.csv", raw)
    save(OUT / "receipt.json", {"protocol_sha256": sha256(lock), "paired_documents": len(raw),
         "summary_sha256": sha256(OUT / "summary.csv"), "per_document_sha256": sha256(OUT / "per_document.csv")})


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
