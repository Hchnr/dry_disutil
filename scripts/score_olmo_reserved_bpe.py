"""Score the admitted joint student on the identical bytes of 512 new C4 hosts."""

import argparse
import json
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import compare, normalized_inputs, source_plan
from report_query_frontier import save as save_table
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

REPORT = Path("reports/query_compact/olmo3_bpe_joint_frontier/reserved_hosts")


def verify_primary(plan):
    joint = Path(plan["joint_plan"])
    result = json.loads((joint.parent / "holdout_vs_dense_decision.json").read_text())
    if not result["admitted"] or result["plan_sha256"] != sha256(joint):
        raise ValueError("Frozen joint student has not passed the primary held-out cohorts")
    chosen = json.loads((joint.parent.parent / "admission.json").read_text())["selected_removed"]
    if json.loads(joint.read_text())["removed"] != chosen:
        raise ValueError("Only the development-selected student can enter the additional holdout")


@torch.inference_mode()
def measure(args, plan):
    verify_primary(plan)
    target = Path(plan["models"][args.arm]["path"])
    if any(sha256(target / file) != value for file, value in plan["models"][args.arm]["weights"].items()):
        raise ValueError("The frozen checkpoint parameters changed")
    tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
    settings = json.loads(Path(plan["joint_plan"]).read_text())
    config = json.loads((target / "config.json").read_text())
    model = load_checkpoint(target, args.device)
    if sum(p.numel() for p in model.parameters()) != plan["models"][args.arm]["parameters"]:
        raise ValueError("Unexpected actual parameter count")
    text = normalized_inputs(Path(plan["data"]), settings["byte_limit"])
    ids = {key: tokenizer.encode(value, add_special_tokens=False).ids for key, value in text.items()}
    if any(len(tokens) + 1 > settings["context"] or tokenizer.decode(tokens, skip_special_tokens=False) != text[key]
           for key, tokens in ids.items()):
        raise ValueError("Text did not fit the fixed context with exact UTF-8 reconstruction")
    prepared = list(batches([next(wiki_windows(key, [config["eos_token_id"], *tokens], settings["context"]))
                              for key, tokens in ids.items()], settings["tokens_per_batch"]))
    with olmo_layer_rope(model):
        rows = score_task(model, prepared, 4096, True)
    if sorted(text) != [row["id"] for row in rows]:
        raise ValueError("Incomplete fresh-host scores")
    if args.arm == "student":
        mapping = json.loads((target / "mapping.json").read_text())["student_to_teacher_ids"]
        ids = {key: [mapping[token] for token in seq] for key, seq in ids.items()}
    dump(args.plan.parent / f"{args.arm}.json", {
        "plan_sha256": sha256(args.plan),
        "rows": [{**row, "bytes": len(text[row["id"]].encode("utf-8"))} for row in rows],
        "tokenization_sha256": {key: sha256_ids(value) for key, value in ids.items()},
    })
    print(args.arm, len(rows), flush=True)


def sha256_ids(tokens):
    import hashlib

    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def summarize(args, plan):
    verify_primary(plan)
    runs = {name: json.loads((args.plan.parent / f"{name}.json").read_text()) for name in plan["models"]}
    if any(value["plan_sha256"] != sha256(args.plan) for value in runs.values()):
        raise ValueError("The reserved host scores were not generated under the same protocol")
    dense_ids = runs["teacher"]["tokenization_sha256"]
    if dense_ids != runs["anchor"]["tokenization_sha256"]:
        raise ValueError("The dense and anchor tokenizations must be identical")
    changed = sum(value != dense_ids[key] for key, value in runs["student"]["tokenization_sha256"].items())
    rows = []
    for arm, ref in (("anchor", "teacher"), ("student", "teacher"), ("student", "anchor")):
        bpb, change, low, high = compare(runs[arm]["rows"], runs[ref]["rows"])
        rows.append({"name": arm, "reference": ref, "documents": len(runs[arm]["rows"]), "bits_per_byte": bpb,
                     "change_percent": change, "lower": low, "upper": high, "local_pass": high <= 2,
                     "changed_tokenization": 0 if arm == "anchor" else changed})
        print(arm, ref, change, low, high, flush=True)
    save_table(args.plan.parent / "summary.csv", rows)
    save_table(args.plan.parent / "per_document.csv", [{"name": name, **row}
              for name, source in runs.items() for row in source["rows"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--arm", choices=("teacher", "anchor", "student"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    plan = source_plan(args.plan)
    (measure if args.arm else summarize)(args, plan)
