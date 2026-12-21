"""Audit already-scored rare targets after both same-budget checkpoints seal."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import audit_olmo32b_witness_copy_targets as original
import olmo32b_rare_output_row_exchange as trial
from tokenizers import Tokenizer
import torch

from drydistill.eval_data import read_jsonl

REPORT = trial.REPORT / "same_real_targets"
shared = trial.shared


def key(row):
    return tuple(row[name] for name in ("id", "token_id", "causal_prefix_tokens", "prior_distance"))


def coverage():
    built = trial.REPORT / "construction.json"
    candidates = trial.base.read(built)["roles"]
    tok = Tokenizer.from_file(str(trial.first.PARENT / "tokenizer.json"))
    benchmarks = {
        task: ((row.item, row.targets) for batch in shared.task_inputs(
            folder, task, tok, shared.PROTOCOL, shared.PROTOCOL, None) for row in batch.rows)
        for task, folder in shared.TASKS.items()
    }
    clean = trial.base.read(trial.first.accepted.GLOBAL / "protocol.json")["fresh"]["records"]
    benchmarks["fresh_c4"] = ((doc["id"], doc["ids"][1:]) for doc in clean)
    indices = {
        role: {"restored": set(candidates[role]["restored_exact_ids"]),
               "paid": set(candidates[role]["new_compact_ids"])} for role in trial.ROLES
    }
    cohorts = {}
    for task, records in benchmarks.items():
        total = 0
        exposures = {role: {kind: Counter() for kind in indices[role]} for role in trial.ROLES}
        for document, targets in records:
            total += len(targets)
            for role, groups in indices.items():
                for kind, ids in groups.items():
                    count = sum(token in ids for token in targets)
                    if count:
                        exposures[role][kind][document] += count
        cohorts[task] = {"tokens": total, "arms": {
            role: {kind: {"hits": sum(docs.values()), "documents": len(docs),
                          "largest_document_count": max(docs.values(), default=0)}
                   for kind, docs in groups.items()}
            for role, groups in exposures.items()}}
    shared.save(trial.REPORT / "matched_target_exposure.json", {"construction_sha256": shared.sha256(built),
                "method": "Count gold logical IDs after both arms are fitted. No output-head inference.",
                "cohorts": cohorts})
    print("Post-selection gold exposure", cohorts, flush=True)


def run(devices):
    archive = {task: original.REPORT / f"{task}.jsonl" for task in shared.TASKS}
    known = {task: {key(row): row for row in read_jsonl(path)} for task, path in archive.items()}
    construction = trial.REPORT / "construction.json"
    candidates = trial.base.read(construction)["roles"]
    sources = [Path(__file__), Path(original.__file__), construction,
               trial.REPORT / "matched_exchanges.json", *archive.values()]
    sources.extend(trial.OUT / role / trial.first.accepted.MANIFEST for role in trial.ROLES)
    if sum(map(len, known.values())) != 40:
        raise ValueError("Expected all 40 fixed locations from the previous diagnostic")
    contract = {"source_sha256": {str(source): shared.sha256(source) for source in sources},
                "devices": [str(d) for d in devices],
                "keys": {task: [list(value) for value in rows] for task, rows in known.items()},
                "scope": "Post-score replay. No row selection, parameter changes, or newly opened holdouts."}
    lock = REPORT / "predeclared_keys.json"
    if lock.exists() and trial.base.read(lock) != contract:
        raise ValueError("Frozen forensic role or target changed")
    if not lock.exists():
        shared.save(lock, contract)
    with patch.object(original, "REPORT", REPORT), patch.multiple(
            trial.witnesses, OUT=trial.OUT, ROLES=trial.ROLES):
        original.run(devices)
    result = {}
    for task, saved in known.items():
        raw = REPORT / f"{task}.jsonl"
        rows = list(read_jsonl(raw))
        if Counter(map(key, rows)) != Counter(saved.keys()):
            raise ValueError("One or more original forensic keys were modified")
        outputs = {}
        for role in trial.ROLES:
            exact = set(candidates[role]["restored_exact_ids"])
            restored = [row for row in rows if row["token_id"] in exact]
            restored_logit_differences = [
                abs(row["heads"][role]["target_logit"] - row["heads"]["complete_output"]["target_logit"])
                for row in restored
            ]
            outputs[role] = {"restored_positions": len(restored),
                             "restored_distinct_rows": len({row["token_id"] for row in restored}),
                             "restored_max_abs_logit_difference": max(restored_logit_differences, default=0.0),
                             "all_targets_delta_nll_nats": sum(row["heads"][role]["target_nll"]
                                 - row["heads"]["prior"]["target_nll"] for row in rows)}
        for row in rows:
            old = saved[key(row)]["heads"]
            if any(row["heads"][arm] != old[arm] for arm in ("complete_output", "prior")):
                raise ValueError("The complete and old control heads were not reproduced")
        result[task] = {"score_file_sha256": shared.sha256(raw), "targets": len(rows),
                        "arms": outputs, "first_and_repeat": original.summarize(rows)}
    shared.save(REPORT / "replayed.json", {"protocol_sha256": shared.sha256(lock), "tasks": result})
    print("Fixed old true targets", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs=2, default=(1, 3))
    parser.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    if args.coverage_only:
        coverage()
        return
    if len(set(args.devices)) != 2:
        parser.error("Two distinct CUDA devices are required")
    REPORT.mkdir(exist_ok=True)
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lease = locks.enter_context((trial.base.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        run([torch.device(f"cuda:{index}") for index in args.devices])


if __name__ == "__main__":
    main()
