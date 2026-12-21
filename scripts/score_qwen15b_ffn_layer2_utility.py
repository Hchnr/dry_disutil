"""Score only the existing other-layers factorial entity on the original English protocol."""

import argparse
from pathlib import Path

from report_query_frontier import relative, save as csv_save
from score_qwen15b_anchored_ffn import REPORT as ANCHOR
from score_qwen15b_ffn_layer2_factorial import REPORT, WORK
from score_qwen15b_multilingual_ffn import REPORT as BALANCED
from score_qwen15b_multilingual_ffn import check_rows, formal, language
from score_qwen15b_vocab_subspace import hash_weight, read

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save

ARM = "other_layers"


def run(args):
    original = read(BALANCED / "plan.json")
    causal, construction = [read(args.report / name) for name in ("plan.json", "construction.json")]
    for name, expected in construction["files"][ARM].items():
        if hash_weight(args.work / ARM / name) != expected:
            raise ValueError("Changed original frozen physical factorial entity")
    sources = [(BALANCED, "balanced_response"), (ANCHOR, "anchored")]
    legacy_english = {"parent_factorial": sha256(args.report / "plan.json"),
                      "selected_physical_model": ARM, "model_hashes": construction["files"][ARM],
                      "original_language": {k: original[k] for k in ("development", "independent", "old_language")},
                      "original_general": original["comparison_cache"]["formal"],
                      "previously_seen_slices": "Original English PG-19 and C4 are descriptive after prior arms were evaluated.",
                      "comparisons": {}, "script_sha256": sha256(__file__)}
    for root, role in sources:
        base = Path(read(root / "plan.json")["work"]) / "scores"
        legacy_english["comparisons"][role] = {}
        for stage in ("development", "independent"):
            for spec in original[stage].values():
                task = spec["task"]
                path = base / stage / task / role
                legacy_english["comparisons"][role][f"{stage}/{task}"] = {
                    "path": str(path), "hashes": {name: sha256(path / name) for name in ("collected.json", f"{task}.jsonl")}}
    lock = args.report / "original_english_protocol.json"
    if lock.exists() and read(lock) != legacy_english:
        raise ValueError("Changed original benchmark data, official scoring, or already-frozen factorial candidate")
    if not lock.exists():
        save(lock, legacy_english)
    plan = {**original, "parameters": {ARM: causal["physical_parameters"]}}
    language(args, plan, "development", [ARM])
    language(args, plan, "independent", [ARM])
    for stage in ("development", "independent"):
        paired = []
        for spec in original[stage].values():
            task = spec["task"]
            rows = read_run(args.work / "scores" / stage / task / ARM)[1][task]
            for role, entries in legacy_english["comparisons"].items():
                record = entries[f"{stage}/{task}"]
                path = Path(record["path"])
                if any(sha256(path / name) != h for name, h in record["hashes"].items()):
                    raise ValueError("Changed stored matched evidence for a causal control")
                control = read_run(path)[1][task]
                check_rows(rows, control)
                _, delta, lo, hi = relative(rows, control)
                paired.append({"task": task, "reference": role, "items": len(rows), "relative_percent": delta,
                               "lower": lo, "upper": hi})
        csv_save(args.report / stage / "paired_factorial_stock.csv", paired)
    formal(args, plan, construction, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    run(parser.parse_args())
