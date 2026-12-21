"""Replay every actual compressed target on the same frozen BF16 hidden states."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import olmo32b_rare_output_witnesses as witness
from tokenizers import Tokenizer
import torch

first = witness.first
REPORT = witness.REPORT / "true_targets"


def hits(batch, mask):
    count = 0
    found = []
    for row in batch.rows:
        for position, target in zip(row.predicted_from, row.targets, strict=True):
            if target in mask:
                end = position + 1
                last = next((i for i in range(position, -1, -1) if row.ids[i] == target), None)
                found.append((count, row.item, target, end, None if last is None else end - last))
            count += 1
    return found


def summarize(rows):
    output = {}
    for label, select in (
        ("all", lambda _: True),
        ("previously_in_window", lambda row: row["prior_distance"] is not None),
        ("first_in_window", lambda row: row["prior_distance"] is None),
    ):
        picked = [row for row in rows if select(row)]
        if not picked:
            continue
        output[label] = {"count": len(picked), "head_means": {}}
        for arm in picked[0]["heads"]:
            values = [row["heads"][arm] for row in picked]
            output[label]["head_means"][arm] = {key: sum(x[key] for x in values) / len(values) for key in values[0]}
    return output


@torch.inference_mode()
def run(devices):
    protocol, _ = witness.freeze()
    receipt = witness.REPORT / "construction.json"
    if first.base.read(receipt)["protocol_sha256"] != first.shared.sha256(witness.REPORT / "protocol.json"):
        raise ValueError("The diagnostic expects the frozen witness factors")
    source = first.REPORT / "descriptive_copy_targets.json"
    known = first.base.read(source)["domains"]
    REPORT.mkdir(parents=True, exist_ok=True)
    paths = {"prior": witness.PARENT} | {role: witness.OUT / role for role in witness.ROLES}
    artifacts = {str(path): first.shared.sha256(path) for path in (
        Path(__file__), receipt, source, *(d / first.accepted.MANIFEST for d in paths.values()))}
    lock = REPORT / "protocol.json"
    plan = {"sources": artifacts, "scope": "Post-selection diagnostic of exactly the original real tail targets, "
            "partitioned by whether each ID is present earlier in the same context window."}
    if lock.exists() and first.base.read(lock) != plan:
        raise ValueError("The real-target comparison is already frozen")
    if not lock.exists():
        first.shared.save(lock, plan)
    with patch.object(first.multi, "ROLE", "static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    heads = {"complete_output": model.lm_head} | {k: witness.stored_head(p, devices[0]) for k, p in paths.items()}
    tok = Tokenizer.from_file(str(first.PARENT / "tokenizer.json"))
    mask = set(protocol["tail"])
    result = {}
    settings = first.shared.PROTOCOL
    dev = devices[0]
    with first.shared.olmo_layer_rope(model):
        for task, folder in first.shared.TASKS.items():
            saved = []
            for batch in first.shared.task_inputs(folder, task, tok, settings, settings, None):
                affected = hits(batch, mask)
                if not affected:
                    continue
                hidden = model.model(input_ids=batch.ids.to(dev), use_cache=False).last_hidden_state
                h = hidden.flatten(0, 1).index_select(0, batch.select.to(dev))
                chunk = settings["logits_chunk"]
                for start in range(0, len(h), chunk):
                    relevant = [row for row in affected if start <= row[0] < start + chunk]
                    if not relevant:
                        continue
                    x = h[start:start + chunk]
                    at = torch.tensor([row[0] - start for row in relevant], device=dev)
                    gold = torch.tensor([row[2] for row in relevant], device=dev)
                    measures = {}
                    for name, head in heads.items():
                        logits = head(x).index_select(0, at).float()
                        z, y = logits.logsumexp(-1), logits.gather(-1, gold[:, None]).flatten()
                        measures[name] = torch.stack((y, z - y), 1).tolist()
                    for j, (_, item, token, prefix, distance) in enumerate(relevant):
                        saved.append({"id": item, "token_id": token, "causal_prefix_tokens": prefix,
                                      "prior_distance": distance, "heads": {name: dict(zip(
                                          ("target_logit", "target_nll"), values[j], strict=True))
                                          for name, values in measures.items()}})
            observed = summarize(saved)
            expected = known[task]
            if (len(saved) != expected["target_total"] or
                    sum(row["prior_distance"] is not None for row in saved) != expected["reappearing_in_same_context_window"]):
                raise ValueError("Did not reproduce the complete previously established real-target set")
            result[task] = observed
            first.shared.save(REPORT / f"{task}.jsonl", saved, lines=True)
            print(task, observed, flush=True)
    first.shared.save(REPORT / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs=2, default=(0, 2))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Two distinct GPU indices are required")
    with ExitStack() as locks:
        for gpu in sorted(args.devices):
            lease = locks.enter_context((first.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        run([torch.device(f"cuda:{gpu}") for gpu in args.devices])
