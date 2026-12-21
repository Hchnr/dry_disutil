"""Count compressed output targets in the archived original development token batches."""

from collections import Counter

from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
from drydistill.eval_score import batches, wiki_windows
import olmo32b_rank256_risk as trial


def count(batch_iter, tail, scores):
    hits, positions = Counter(), Counter()
    tail_ids = Counter()
    for batch in batch_iter:
        for row in batch.rows:
            positions[row.item] += len(row.targets)
            observed = [token for token in row.targets if token in tail]
            hits[row.item] += len(observed)
            tail_ids.update(observed)
    reference = {row["id"]: row["tokens"] for row in read_jsonl(scores)}
    if dict(positions) != reference:
        raise ValueError("Exposure count must reproduce the archived cohort's exact target inventory")
    total = sum(positions.values())
    affected = [hits[key] for key in positions if hits[key]]
    return {"documents": len(positions), "target_positions": total, "tail_targets": sum(affected),
            "tail_target_fraction": sum(affected) / total, "documents_with_tail_targets": len(affected),
            "distinct_tail_target_ids": len(tail_ids), "max_hits_for_one_tail_id": max(tail_ids.values(), default=0),
            "max_tail_targets_per_document": max(affected, default=0), "target_inventory_sha256": trial.shared.sha256(scores)}


def run():
    plan = trial.base.read(trial.REPORT / "protocol.json")
    tail = set(plan["teacher_output_tail"])
    tokenizer = Tokenizer.from_file(str(trial.PARENT / "tokenizer.json"))
    result = {}
    for name, folder in trial.shared.TASKS.items():
        protocol = trial.shared.PROTOCOL
        inputs = trial.shared.task_inputs(folder, name, tokenizer, protocol, protocol, None)
        scores = trial.PARENT_REPORT / "development" / f"{name}.jsonl"
        result[name] = count(inputs, tail, scores)
    fresh = trial.base.read(trial.first.accepted.GLOBAL / "protocol.json")["fresh"]["records"]
    sequences = (x for row in fresh for x in wiki_windows(row["id"], row["ids"], 2048))
    result["fresh_c4"] = count(batches(sequences, trial.shared.PROTOCOL["tokens_per_batch"]),
                             tail, trial.PARENT_REPORT / "fresh_c4.jsonl")
    trial.shared.save(trial.REPORT / "development_tail_exposure.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    run()
