"""Measure language-specific costs of fixed OLMo BPE decisions on public WMT24++ text."""

import argparse
import json
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import compare, normalized_inputs, source_plan
from report_query_frontier import save as save_table
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import sha256
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

REPORT = Path("reports/query_compact/olmo3_bpe_wmt24pp")


@torch.inference_mode()
def evaluate(args, plan):
    case = plan["models"][args.arm]
    folder = Path(case["path"])
    if any(sha256(folder / path) != digest for path, digest in case["files"].items()):
        raise ValueError(f"The frozen weights or tokenizer changed for {args.arm}")
    dump_path = args.plan.parent / f"{args.arm}.json"
    if dump_path.exists():
        raise ValueError(f"The arm has already been scored: {args.arm}")
    config = json.loads((folder / "config.json").read_text())
    original = Tokenizer.from_file(str(Path(plan["models"]["teacher"]["path"]) / "tokenizer.json"))
    if case["encoding"] == "visibility":
        tokenizer = VisibleBPE.from_pretrained(folder)
    else:
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if case["reindexed"]:
        stock_ids = json.loads((folder / "mapping.json").read_text())["student_to_teacher_ids"]
    else:
        stock_ids = list(range(config["vocab_size"]))
    model = load_checkpoint(folder, args.device)
    if len(stock_ids) != config["vocab_size"] or sum(p.numel() for p in model.parameters()) != case["parameters"]:
        raise ValueError("The evaluated model differs from the registered format or physical count")
    with olmo_layer_rope(model):
        cohorts = {}
        for locale, detail in plan["corpora"].items():
            texts = normalized_inputs(Path(detail["path"]), plan["byte_limit"])
            sequences, evidence = [], {}
            batch = tokenizer.encode_batch(list(texts.values()), add_special_tokens=False)
            reference = original.encode_batch(list(texts.values()), add_special_tokens=False)
            for (doc, text), encoding, native in zip(texts.items(), batch, reference, strict=True):
                ids = encoding.ids
                if not ids or len(ids) + 1 > plan["context"] or tokenizer.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError(f"Tokenization did not roundtrip the common bytes for {locale}/{doc}")
                original_ids = native.ids
                evidence[doc] = {"bytes": len(text.encode("utf-8")), "native_tokens": len(original_ids),
                                 "changed": [stock_ids[i] for i in ids] != original_ids}
                prefix = [config["eos_token_id"], *ids]
                sequences.append(next(wiki_windows(doc, prefix, plan["context"])))
            prepared = list(batches(sequences, plan["tokens_per_batch"]))
            rows = score_task(model, prepared, 4096, True)
            if sorted(texts) != [row["id"] for row in rows] or len(rows) != detail["documents"]:
                raise ValueError(f"Missing raw score rows for {locale}")
            cohorts[locale] = [{**row, **evidence[row["id"]]} for row in rows]
            print(args.arm, locale, len(rows), sum(x["tokens"] for x in rows), flush=True)
    dump(dump_path, {"plan_sha256": sha256(args.plan), "corpora": cohorts})


def summarize(args, plan):
    out = args.plan.parent
    runs = {case: json.loads((out / f"{case}.json").read_text()) for case in plan["models"]}
    if any(run["plan_sha256"] != sha256(args.plan) for run in runs.values()):
        raise ValueError("Multilingual diagnostics have different evaluation plans")
    summary, documents = [], []
    refs = [(name, "teacher") for name in runs if name != "teacher"]
    refs.extend((name, "anchor") for name in ("native6477", "direct6937", "visible6937"))
    refs.append(("visible6937", "direct6937"))
    for locale in plan["corpora"]:
        for arm, run in runs.items():
            documents.extend({"locale": locale, "name": arm, **row} for row in run["corpora"][locale])
        for arm, ref in refs:
            rows, baseline = [runs[label]["corpora"][locale] for label in (arm, ref)]
            bits, change, low, high = compare(rows, baseline)
            count = sum(row["tokens"] for row in rows)
            baseline_count = sum(row["tokens"] for row in baseline)
            summary.append({"locale": locale, "name": arm, "reference": ref, "documents": len(rows),
                            "bits_per_byte": bits, "change_percent": change, "lower": low, "upper": high,
                            "documents_changed_from_original": sum(row["changed"] for row in rows),
                            "tokens": count, "reference_tokens": baseline_count,
                            "token_change_percent": 100 * (count / baseline_count - 1)})
    save_table(out / "summary.csv", summary)
    save_table(out / "per_document.csv", documents)
    for row in summary:
        if row["reference"] == "teacher":
            print(row["name"], row["locale"], row["change_percent"], row["upper"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--arm", choices=("teacher", "anchor", "native6477", "direct6937", "visible6937"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    plan = source_plan(args.plan)
    (evaluate if args.arm else summarize)(args, plan)
