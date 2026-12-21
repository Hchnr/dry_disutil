"""Serialize the unchanged paired results and compare the pre-exported mask-only ablation."""

import argparse
import csv
from pathlib import Path

import score_olmo_bpe_vocab_body_channel_swaps as scorer
from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import compare
from report_olmo_bpe_joint import scores

from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def save_union(path, rows):
    """Cached rows omit the optional candidate tokenization fields."""
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def development():
    output = scorer.ROOT / "development"
    original = output / "summary.csv"
    before = file_hash(original) if original.exists() else None
    scorer.save = save_union
    scorer.report(output / "plan.json", "development")
    after = file_hash(original)
    if before is not None and before != after:
        raise ValueError("The CSV serialization recovery changed a numerical comparison")
    files = (Path(__file__), Path(scorer.__file__), Path("scripts/score_olmo_wmt_bpe.py"),
             Path("src/drydistill/eval_score.py"), Path("src/drydistill/width_search.py"),
             Path("src/drydistill/bpe_visibility.py"), Path("src/drydistill/olmo_rope.py"))
    dump(output / "report_serialization.json", {"changes": "Union of archived columns for heterogeneous raw score rows.",
          "original_summary_sha256": before, "recovered_summary_sha256": after,
          "files": {str(path): file_hash(path) for path in files}})


def ablation():
    output = scorer.ROOT / "ablation"
    dev = scorer.ROOT / "development/per_document.csv"
    reference = scores(dev)
    summary, examples, raw = [], [], {}
    for subset in ("english", "opus"):
        path = output / subset / "plan.json"
        run_path = output / subset / "ascii.json"
        run = read_json(run_path)
        if run["plan_sha256"] != file_hash(path):
            raise ValueError("The direct ablation did not use the locked raw text and weights")
        raw[subset] = file_hash(run_path)
        for name, rows in run["corpora"].items():
            examples.extend({"cohort": name, **row} for row in rows)
            for label, baseline, changed in (("swap_only_vs_original, no_fold", reference["direct", name], rows),
                                              ("swap_then_fold_vs_swap_only", rows, reference["swapped", name])):
                bpb, delta, lower, upper = compare(changed, baseline)
                summary.append({"cohort": name, "comparison": label, "bpb": bpb, "delta_percent": delta,
                                "lower": lower, "upper": upper})
                print(name, label, delta, lower, upper, flush=True)
    save_union(output / "summary.csv", summary)
    save_union(output / "per_document.csv", examples)
    dump(output / "provenance.json", {"mechanism_only": True, "score_files_sha256": raw,
                                     "frozen_development_rows_sha256": file_hash(dev)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "ablation"))
    args = parser.parse_args()
    development() if args.stage == "development" else ablation()
