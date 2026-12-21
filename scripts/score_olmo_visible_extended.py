"""Recheck the admitted 6.937% checkpoint on reserved C4 hosts and long PG-19 bytes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from long_book_nll import collect
from olmo_bpe_weight_trim import compare, source_plan
from report_query_frontier import save as save_table

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope


def prepare(spec, model, tokenizer):
    dense = json.loads(Path(spec["dense_scores"]).read_text())["rows"]
    source = {row["id"]: row["text"] for row in read_jsonl(Path(spec["corpus"]))}
    sequences, evidence = [], {}
    for row in dense:
        doc = row["id"]
        raw = source[doc].encode("utf-8")[:row["bytes"]]
        if len(raw) != row["bytes"] or ("input_sha256" in row and hashlib.sha256(raw).hexdigest() != row["input_sha256"]):
            raise ValueError(f"Previously frozen raw span differs for {doc}")
        text = raw.decode("utf-8")
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) + 1 > spec["context"] or tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"The admitted student failed to encode exactly the same text for {doc}")
        original = tokenizer.graph_ids(text)
        if row["tokens"] != len(original):
            raise ValueError(f"Dense reference uses different original target tokens for {doc}")
        row_ids = [tokenizer.student_to_graph_ids[i] for i in ids]
        seq = [model.config.eos_token_id, *ids]
        sequences.append(next(wiki_windows(doc, seq, spec["context"])))
        evidence[doc] = {"bytes": len(raw), "changed": row_ids != original}
    return dense, list(batches(sequences, spec["tokens_per_batch"])), evidence


@torch.inference_mode()
def run(args):
    plan = source_plan(args.plan)
    decision = json.loads(Path(plan["holdout_decision"]).read_text())
    if decision["selected"] != plan["candidate_name"]:
        raise ValueError("Only the admitted visible BPE candidate can enter supplementary cohorts")
    folder = Path(plan["checkpoint"])
    if any(sha256(folder / name) != digest for name, digest in plan["weights"].items()):
        raise ValueError("The physical candidate changed before the supplementary scoring")
    tokenizer = VisibleBPE.from_pretrained(folder)
    model = load_checkpoint(folder, args.device)
    output, all_rows = [], []
    with olmo_layer_rope(model):
        for cohort, spec in plan["cohorts"].items():
            dense, prepared, evidence = prepare(spec, model, tokenizer)
            if spec["context"] > 4096:
                scored = collect(model, prepared, 2048, args.device)
            else:
                scored = score_task(model, prepared, 4096, True)
            if [row["id"] for row in scored] != [row["id"] for row in dense]:
                raise ValueError("Supplementary scoring did not cover the same documents")
            student = [{**row, **evidence[row["id"]]} for row in scored]
            refs = {"dense": dense}
            if "anchor_scores" in spec:
                refs["anchor"] = json.loads(Path(spec["anchor_scores"]).read_text())["rows"]
            for label, scores in refs.items():
                bpb, delta, low, high = compare(student, scores)
                output.append({"cohort": cohort, "reference": label, "documents": len(scores), "bits_per_byte": bpb,
                               "change_percent": delta, "lower": low, "upper": high, "pass_at_2pct": high <= 2,
                               "changed_from_original": sum(row["changed"] for row in student),
                               "tokens": sum(row["tokens"] for row in student),
                               "reference_tokens": sum(row["tokens"] for row in scores)})
                print(cohort, label, delta, low, high, flush=True)
            all_rows.extend({"cohort": cohort, "name": "student", **row} for row in student)
    save_table(args.plan.parent / "summary.csv", output)
    save_table(args.plan.parent / "per_document.csv", all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo3_bpe_visibility/extended/plan.json"))
    parser.add_argument("--device", default="cuda:7")
    run(parser.parse_args())
