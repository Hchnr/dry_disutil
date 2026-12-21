"""Complete paired OPUS reporting with the original full Qwen teacher."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from score_qwen15b_multilingual_subspace import ENGLISH, OPUS_TEST, REPORT, hash_weight, read
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task


def run(args):
    path = args.report / "opus" / "full_teacher_protocol.json"
    source_plan = read(args.report / "plan.json")
    source = Path(source_plan["source"])
    full = Path(source_plan["work"]) / "opus_lm_data"
    original_scores = args.report / "opus" / "per_document.csv"
    score_config = read(ENGLISH / "opus_exposure/protocol.json")["settings"]
    plan = {"candidate_plan_sha256": sha256(args.report / "plan.json"),
            "candidate_score_sha256": sha256(original_scores), "test_sha256": sha256(OPUS_TEST),
            "settings": score_config, "dense_teacher_source": str(source),
            "teacher_hashes": source_plan["source_sha256"], "teacher_device": args.device,
            "code_sha256": sha256(__file__)}
    if path.exists() and read(path) != plan:
        raise ValueError("Changed the supplementary full-teacher comparison")
    if not path.exists():
        save(path, plan)
    if args.freeze_only:
        return
    if any(hash_weight(source / k) != v for k, v in plan["teacher_hashes"].items()):
        raise ValueError("Changed the frozen complete Qwen teacher")
    model = load_checkpoint(source, args.device)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    by_lang = defaultdict(dict)
    with original_scores.open() as file:
        for row in csv.DictReader(file):
            by_lang[row["language"]][row["id"]] = row
    output, per_doc = [], []
    for lang, spec in read(OPUS_TEST)["cohorts"].items():
        task = f"wiki_opus_{lang}"
        if sha256(full / f"{task}.jsonl") != spec["sha256"]:
            raise ValueError("Changed the fixed test document")
        rows = score_task(model, task_inputs(full, task, tokenizer, score_config, score_config, None),
                          score_config["logits_chunk"], True)
        tested = [by_lang[lang][row["id"]] for row in rows]
        if [row["tokens"] for row in rows] != [int(row["tokens"]) for row in tested] or len(rows) != spec["documents"]:
            raise ValueError("Original Qwen teacher and all scored candidates must have identical token targets")
        for key, group in (("multilingual_nll", "multilingual_subspace"), ("exact_same_ffn_nll", "exact_same_ffn"),
                           ("english_selected_nll", "english_subspace")):
            student = [{"id": row["id"], "tokens": row["tokens"], "nll": float(test[key])}
                       for row, test in zip(rows, tested, strict=True)]
            ppl, change, low, high = relative(student, rows)
            output.append({"language": lang, "model": group, "items": len(rows), "ppl": ppl,
                           "relative_percent": change, "lower": low, "upper": high})
        per_doc.extend({"language": lang, "id": row["id"], "tokens": row["tokens"], "teacher_nll": row["nll"]}
                       for row in rows)
        print("Full dense multilingual teacher", lang, len(rows), flush=True)
    csv_save(path.parent / "full_teacher_summary.csv", output)
    csv_save(path.parent / "full_teacher_per_document.csv", per_doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
