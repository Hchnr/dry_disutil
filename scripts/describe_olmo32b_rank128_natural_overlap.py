"""Measure post-construction overlap between training-selected tail IDs and development targets."""

from tokenizers import Tokenizer

from drydistill.eval_score import batches, wiki_windows
from describe_olmo32b_rank256_exposure import count
import olmo32b_rank128_conditional_tail as trial


def run():
    construction = trial.base.read(trial.REPORT / "construction.json")
    windows = trial.REPORT / "natural_fit_windows.json"
    if construction["natural_fit_windows_sha256"] != trial.shared.sha256(windows):
        raise ValueError("Only already frozen natural training targets may enter the exposure analysis")
    protected = {window["target"] for window in trial.base.read(windows)}
    tokenizer = Tokenizer.from_file(str(trial.CONTROL / "tokenizer.json"))
    inventory = {}
    protocol = trial.shared.PROTOCOL
    for name, folder in trial.shared.TASKS.items():
        inputs = trial.shared.task_inputs(folder, name, tokenizer, protocol, protocol, None)
        inventory[name] = count(inputs, protected, trial.CONTROL_REPORT / "development" / f"{name}.jsonl")
    fresh = trial.base.read(trial.first.accepted.GLOBAL / "protocol.json")["fresh"]["records"]
    sequences = (window for row in fresh for window in wiki_windows(row["id"], row["ids"], 2048))
    inventory["fresh_c4"] = count(batches(sequences, protocol["tokens_per_batch"]), protected,
                                  trial.CONTROL_REPORT / "fresh_c4.jsonl")
    trial.shared.save(trial.REPORT / "natural_development_overlap.json", {
        "natural_train_distinct_tail_ids": len(protected),
        "windows_sha256": construction["natural_fit_windows_sha256"],
        "development_target_overlap": inventory,
    })
    print(inventory, flush=True)


if __name__ == "__main__":
    run()
