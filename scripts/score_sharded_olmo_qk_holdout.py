"""Paired PG-19/C4 holdout for the already frozen OLMo 3 32B Q/K candidate."""

import argparse
import fcntl
import gc
import hashlib
import json
from pathlib import Path

import torch
from long_book_nll import collect
from score_sharded_olmo_qk import TASKS, compare, completed, freeze, load_sharded, verify_payload
from tokenizers import Tokenizer

from drydistill import olmo_rope
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import batches, score_task, wiki_windows

PROJECT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT / "reports/query_compact"
ORIGINAL_32B = REPORTS / "32b_freeze_layer_rope.json"
ORIGINAL_HOLDOUT = REPORTS / "layered_ffn_holdout_protocol.json"
ORIGINAL_HOLDOUT_HASHES = REPORTS / "layered_ffn_holdout_freeze.sha256"
ALIASES = ("teacher", "qk")
BOOK_ORDER = "drydistill-long-ppl-v1/"


def frozen_plan(source, development):
    checked = development / "freeze.json"
    if sha256(checked) != sha256(ORIGINAL_32B):
        raise ValueError("The development run must match the original frozen per-layer RoPE study")
    original = json.loads(checked.read_text())
    current = {**freeze(source, "per-layer"), "devices": original["devices"], "split_at": original["split_at"]}
    if current != original or sha256(olmo_rope.__file__) != original["code_sha256"]["src/drydistill/olmo_rope.py"]:
        raise ValueError("Changed source or evaluation runtime for the OLMo 3 32B candidate")
    cohorts = json.loads(ORIGINAL_HOLDOUT.read_text())["cohorts"]
    old_hashes = {name: digest for digest, name in
                  (line.split(maxsplit=1) for line in ORIGINAL_HOLDOUT_HASHES.read_text().splitlines())}
    inputs = {}
    for label, cohort in cohorts.items():
        folder = Path(cohort["data"])
        corpus = folder / f"{cohort['task']}.jsonl"
        manifest = folder / "manifest.json"
        for file in (corpus, manifest):
            digest = sha256(file)
            if digest != old_hashes[str(file)]:
                raise ValueError(f"Holdout file differs from the fixed 7B holdout: {file}")
        original_data = json.loads(manifest.read_text())[cohort["task"]]
        if sha256(corpus) != original_data["sha256"]:
            raise ValueError(f"Holdout manifest differs from the corpus: {corpus}")
        inputs[label] = {
            "data": str(folder), "corpus_sha256": original_data["sha256"], "manifest_sha256": sha256(manifest),
            "task": cohort["task"], "documents": cohort["documents"], "context_length": cohort["context"],
            "tokens_per_batch": original["protocol"]["tokens_per_batch"],
            "logits_chunk": original["protocol"]["logits_chunk"], "long": cohort["context"] == 8192,
        }
    code = [Path(__file__).resolve(), PROJECT / "scripts/long_book_nll.py"]
    return {
        "development_freeze_sha256": sha256(checked),
        "original_holdout_sha256": sha256(ORIGINAL_HOLDOUT),
        "code_sha256": {str(path.relative_to(PROJECT)): sha256(path) for path in code},
        "cohorts": inputs, "only_candidate": original["candidate"],
        "devices": original["devices"], "split_at": original["split_at"], "runtime": original["runtime"],
        "decision": "All three document-paired 95% PPL ratio upper bounds must be at most 1.02.",
        "upper_ratio_bound": 1.02, "long_book_order": BOOK_ORDER,
    }, original


def prepare(spec, tokenizer):
    folder, task = Path(spec["data"]), spec["task"]
    if not spec["long"]:
        return task_inputs(folder, task, tokenizer, spec, spec, None)
    rows = sorted(read_jsonl(folder / f"{task}.jsonl"),
                  key=lambda row: hashlib.sha256((BOOK_ORDER + row["id"]).encode()).digest())[:spec["documents"]]
    contexts = (
        window for row in rows for window in wiki_windows(
            row["id"], tokenizer.encode(row["text"], add_special_tokens=False).ids, spec["context_length"]
        )
    )
    return list(batches(contexts, spec["tokens_per_batch"]))


def prior_outputs(development):
    """Link the exact candidate and completed original phase before scoring held-out text."""
    receipts = {"overlay": sha256(development / "overlay" / "overlay.json")}
    for alias in ALIASES:
        prior = development / alias
        for task in TASKS:
            path = prior / f"{task}.jsonl"
            if not completed(path):
                raise ValueError(f"Original 32B evaluation is still incomplete: {path}")
            receipts[f"{alias}/{path.name}"] = sha256(path)
        for name in ("parameters.json", "generation.json"):
            receipts[f"{alias}/{name}"] = sha256(prior / name)
    return receipts


@torch.inference_mode()
def evaluate(args, plan, original):
    admission = args.output / "admission.json"
    receipt = prior_outputs(args.development)
    if admission.exists() and json.loads(admission.read_text()) != receipt:
        raise ValueError("Development weights or outputs changed after the holdout run started")
    save(admission, receipt)
    verify_payload(args.source, original["weights"])
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    prepared = {label: prepare(spec, tokenizer) for label, spec in plan["cohorts"].items()}
    for alias in ALIASES:
        folder = args.output / alias
        folder.mkdir(exist_ok=True)
        remaining = [label for label in prepared if not completed(folder / f"{label}.jsonl")]
        if not remaining:
            continue
        overlay = args.development / "overlay" if alias == "qk" else None
        model = load_sharded(args.source, plan["devices"], plan["split_at"], overlay)
        parameters = sum(p.numel() for p in model.parameters())
        recorded = json.loads((args.development / alias / "parameters.json").read_text())["parameters"]
        if parameters != recorded:
            raise ValueError(f"Original and holdout model parameter counts differ: {alias}")
        with olmo_rope.olmo_layer_rope(model):
            for label in remaining:
                spec = plan["cohorts"][label]
                chunk = spec["logits_chunk"]
                device = model.get_input_embeddings().weight.device
                torch.cuda.synchronize(device)
                rows = (collect(model, prepared[label], chunk, device) if spec["long"]
                        else score_task(model, prepared[label], chunk, fused=True))
                if len(rows) != spec["documents"]:
                    raise ValueError(f"Expected {spec['documents']} paired documents for {label}")
                path = folder / f"{label}.jsonl"
                save(path, rows, lines=True)
                save(path.with_suffix(".sha256"), {"sha256": sha256(path)})
                print("Scored", alias, label, len(rows), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summaries = {}
    for label in prepared:
        compare(args.output, label)
        data = json.loads((args.output / f"{label}_summary.json").read_text())
        data["pass_at_2pct"] = data["paired_ratio_95ci"][1] <= plan["upper_ratio_bound"]
        summaries[label] = data
    save(args.output / "summary.json", {
        "all_holdouts_pass": all(x["pass_at_2pct"] for x in summaries.values()), "cohorts": summaries,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / "freeze.json"
    with (args.output / "run.lock").open("a") as file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, original = frozen_plan(args.source, args.development)
        if lock.exists() and json.loads(lock.read_text()) != plan:
            raise ValueError("Holdout manifest, implementation or checkpoint changed after the freeze")
        if not lock.exists():
            save(lock, plan)
        if not args.freeze_only:
            evaluate(args, plan, original)


if __name__ == "__main__":
    main()
