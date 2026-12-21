"""Verify and summarize the fixed-budget calibration comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from report_query_frontier import relative, save
from report_query_layered_ffn_holdout import checked_scores, read_frozen

from drydistill.eval_report import interval, paired_ppl, read_run

GROUPS = (
    "query_calibration_diversity",
    "query_calibration_context",
    "query_calibration_long2048",
    "query_calibration_tail_ffn",
    "query_calibration_pairtail",
    "query_history_matched",
    "query_history_correlated",
    "query_history_cross_transfer",
)
CONTRASTS = {
    "same_tokens_reset_context": ("rankfisher512", "blockrankfisher512"),
    "same_short_context_vary_document": ("blockrankfisher512", "diverserankfisher512"),
    "same_short_context_dispersion_guard": ("diverserankfisher512", "diverseguard512"),
    "same_four_documents_restore_context": ("diverserankfisher512", "packedrankfisher512"),
    "same_tokens_score_longest_queries": ("rankfisher512", "tailrankfisher512"),
    "same_tokens_reset_2048_context": ("longrankfisher2048", "splitrankfisher2048"),
    "same_2048_context_add_margin": ("longfisher2048", "longrankfisher2048"),
    "same_document_extend_budget": ("rankfisher512", "longrankfisher2048"),
    "same_tail_scores_shift_budget_to_ffn": ("tailrankfisher512", "ffn192_tailrankfisher512"),
    "tail_scores_add_second_full_passage": ("tailrankfisher512", "pairtailmean1024"),
    "same_two_passages_combine_by_maximum": ("pairtailmean1024", "pairtailmax1024"),
    "same_queries_connect_1536_earlier_tokens": ("historylocal512", "historyfull2048"),
    "same_queries_guard_both_history_lengths": ("historyfull2048", "historyguard2048"),
    "same_history_add_real_cross_plane_terms": ("historyfull2048", "historycorr2048"),
    "short_history_diagonal_add_long_cross_plane_terms": ("tailrankfisher512", "historycorrtail2048"),
}


def row(task, control, candidate, reference, observed):
    rng = np.random.default_rng(20261218)
    values = 100*(paired_ppl(observed, reference, 10_000, rng)-1)
    lo, hi = interval(values)
    ratio = np.expm1(sum(a["nll"]-b["nll"] for a, b in zip(observed, reference, strict=True))
                     / sum(a["tokens"] for a in observed))
    return {"task": task, "control": control, "candidate": candidate, "pct_ppl_change": 100*ratio,
            "lower": lo, "upper": hi}


def run(root, output):
    absolute, paired = [], []
    for task in ("wiki_pg19_validation", "wiki_c4_validation"):
        evidence = {}
        for group in GROUPS:
            folder = root / group / task
            with (folder / "summary.csv").open(encoding="utf-8", newline="") as stream:
                names = [a["name"] for a in csv.DictReader(stream)]
            for name in names:
                meta, all_docs = read_run(folder / name)
                docs = all_docs[task]
                if name in evidence and evidence[name] != (meta, docs):
                    raise ValueError(f"Duplicated run differs for {task}/{name}")
                evidence[name] = meta, docs
        base_meta, reference = evidence["teacher"]
        ids = [x["id"] for x in reference]
        for name, (meta, docs) in evidence.items():
            if [x["id"] for x in docs] != ids or any(
                meta[k] != base_meta[k] for k in ("protocol", "data", "tokenizer_sha256")
            ):
                raise ValueError(f"Unpaired result on {task}/{name}")
            if name != "teacher":
                if meta["parameters"] != 6_860_128_256:
                    raise ValueError(f"Physical parameter count changed for {name}")
                absolute.append(row(task, "teacher", name, reference, docs))
        for label, (control, candidate) in CONTRASTS.items():
            paired.append({"contrast": label, **row(task, control, candidate, evidence[control][1],
                                                   evidence[candidate][1])})
    output.mkdir(parents=True, exist_ok=True)
    for name, items in (("development.csv", absolute), ("paired.csv", paired)):
        with (output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, items[0].keys())
            writer.writeheader()
            writer.writerows(items)


def run_holdout(root, output):
    path = output / "tail57_holdout_protocol.json"
    lock = (output / "tail57_holdout_freeze.sha256").read_text(encoding="utf-8")
    frozen = {entry: sha for sha, entry in (line.split(maxsplit=1) for line in lock.splitlines())}
    read_frozen(frozen, str(path))
    plan = json.loads(path.read_text(encoding="utf-8"))
    name = "tailrankfisher512"
    baseline = "tail_transport5098"
    summaries, documents = [], []
    for label, spec in plan["cohorts"].items():
        scores, counts = checked_scores(
            plan, label, spec, root, frozen, expected_usage={name: (plan["calibration_tokens"], 1, 0)}
        )
        if counts[name] != plan["selected_parameters"]:
            raise ValueError(f"Unexpected loaded parameter count in {label}")
        for current, reference in ((name, "teacher"), (baseline, "teacher"), (name, baseline)):
            values = scores[current]
            ppl, delta, low, high = relative(values, scores[reference])
            summaries.append({
                "cohort": label, "model": current, "reference": reference, "parameters": counts[current],
                "documents": len(values), "tokens": sum(row["tokens"] for row in values), "ppl": ppl,
                "pct_ppl_change": delta, "lower": low, "upper": high,
                "pass_at_2pct": high <= 2 if reference == "teacher" else "",
            })
        documents.extend({"cohort": label, "model": alias, **row}
                         for alias, rows in scores.items() for row in rows)
    save(output / "tail57_holdout.csv", summaries)
    save(output / "tail57_holdout_per_document.csv", documents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/calibration_diversity"))
    parser.add_argument("--holdout-results", type=Path)
    args = parser.parse_args()
    if args.holdout_results:
        run_holdout(args.holdout_results, args.output)
    else:
        run(args.results, args.output)
