"""Score the earlier fixed rank-96 checkpoint on the exact new FFN-capacity screen."""

import csv
from pathlib import Path
from unittest.mock import patch

import torch

import export_qwen15b_rank96_weight_parent as rank96
import replay_qwen15b_packed_tail_natural as replay
import score_qwen15b_packed_tail_natural as scorer
import score_qwen15b_rank128_ffn_capacity as ffn
from report_query_frontier import relative, save as csv_save
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

OUT = ffn.REPORT / "matched_rank96_diagnostic"


@torch.inference_mode()
def run():
    fresh = ffn.OUT
    gate = read(fresh / "decision.json")
    if (gate["passed_to_old_strict"] or gate["summary_sha256"] != sha256(fresh / "summary.csv")
            or gate["protocol_sha256"] != sha256(fresh / "protocol.json")):
        raise ValueError("The original failed independent screen is required unchanged")
    older = read(rank96.REPORT / "construction.json")
    current = read(ffn.REPORT / "construction.json")
    checkpoints = {"earlier_rank96": older, "new_rank128_FFN192": current}
    for receipt in checkpoints.values():
        check_files(Path(receipt["path"]), receipt["files"])
    paths = (Path(__file__), Path(rank96.__file__), Path(replay.__file__), Path(scorer.__file__),
             fresh / "protocol.json", fresh / "summary.csv", fresh / "per_document.csv", fresh / "decision.json",
             rank96.REPORT / "construction.json", ffn.REPORT / "construction.json")
    rule = {"entities": checkpoints, "source_sha256": {str(p): sha256(p) for p in paths},
            "physical_parameter_count_ffn_minus_rank96": current["parameters"] - older["parameters"],
            "scope": "Supplemental comparison of two already frozen artifacts after the rank128 FFN192 primary failure. "
                     "Replay all original 256 exact documents and keep the original advancement decision unchanged."}
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "protocol.json"
    if lock.exists() and read(lock) != rule:
        raise ValueError("The matched allocation diagnostic changed")
    if not lock.exists():
        save(lock, rule)
    with patch.object(scorer, "OUT", fresh):
        _, cases, mapping = replay.prepare_replay()
    old_mapping = read(Path(older["path"]) / "mapping.json")
    if any(old_mapping[key] != mapping[key] for key in ("logical_size", "physical_size", "tail_to_prototype")):
        raise ValueError("The older real artifact did not use the same exposure or logical rows")
    with (fresh / "per_document.csv").open() as stream:
        known = {(row["cohort"], row["id"]): row for row in csv.DictReader(stream)}
    model = rank96.load_native(ffn.DEVICE)
    rows, summary = [], []
    for group, documents in cases.items():
        scored = scorer.score(model, documents, mapping, ffn.DEVICE)
        for observation in scored:
            base = known[group, observation["id"]]
            if any(int(base[field]) != observation[field] for field in ("tokens", "rare_tokens")):
                raise ValueError("The original and supplemental models did not score identical positions")
            rows.append({"cohort": group, **observation, "ffn_nll": float(base["nll"]),
                         "ffn_rare_nll": float(base["rare_nll"]), "anchor_nll": float(base[ffn.screen.BASE + "_nll"]),
                         "anchor_rare_nll": float(base[ffn.screen.BASE + "_rare_nll"])})
        print("Matched fixed rank96 diagnostic", group, len(scored), flush=True)
    if len(rows) != len(known):
        raise ValueError("The supplemental score omitted documents")
    for group in (*cases, "pooled_exposed"):
        subset = [row for row in rows if row["cohort"] == group or
                  (group == "pooled_exposed" and row["cohort"].endswith("_exposed"))]
        for view, field in (("natural_full", ""), ("actual_tail", "rare_")):
            active = [row for row in subset if row[field + "tokens"]]
            if not active:
                continue

            def read_value(prefix):
                return [{"id": row["id"], "tokens": row[field + "tokens"], "nll": row[prefix + field + "nll"]}
                        for row in active]

            for name, numerator, denominator in (("rank96_vs_rank128_FFN192", "", "ffn_"),
                                                 ("rank96_vs_qualified_anchor", "", "anchor_")):
                _, change, lo, hi = relative(read_value(numerator), read_value(denominator))
                summary.append({"cohort": group, "view": view, "contrast": name, "documents": len(active),
                                "positions": sum(row[field + "tokens"] for row in active),
                                "relative_pct": change, "lower_pct": lo, "upper_pct": hi})
    csv_save(OUT / "per_document.csv", rows)
    csv_save(OUT / "summary.csv", summary)
    save(OUT / "receipt.json", {"protocol_sha256": sha256(lock), "raw_sha256": sha256(OUT / "per_document.csv"),
                               "summary_sha256": sha256(OUT / "summary.csv"), "paired_documents": len(rows)})


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
