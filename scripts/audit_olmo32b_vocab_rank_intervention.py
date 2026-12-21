"""Replay each half of the stored embedding change on the same 32B body."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

from bench_olmo32b_vocab_single_token_graph import load_codec
from drydistill.eval_data import read_jsonl
from drydistill.eval_score import score_task
import olmo32b_vocab_rank_reallocation as experiment
from tokenizers import Tokenizer
import torch

work, shared, base = experiment.work, experiment.shared, experiment.base
ROLE = experiment.ROLES[0]
TASK = "wiki_pg19_validation"
REPORT = experiment.REPORT / "input_intervention"
ARCHIVED = {"parent": experiment.old.REPORT / "static_refit/development" / f"{TASK}.jsonl",
            "both": experiment.REPORT / ROLE / "development" / f"{TASK}.jsonl"}


def index_scores(path):
    return {item["id"]: item for item in read_jsonl(path)}


def freeze():
    body = experiment.OUT / ROLE
    candidate = base.read(body / experiment.old.MANIFEST)
    parent = base.read(experiment.PARENT / experiment.old.MANIFEST)
    native = tuple(name for name in parent["files"] if name.startswith("model-"))
    if not native or any(candidate["files"][key] != parent["files"][key] for key in native):
        raise ValueError("Hybrid replay requires the same actual body and output projection")
    ref = shared.REPORT / "protocol.json"
    plan = {"edits": {"old_only": "restore precise rows of new mask", "new_only": "restore old tail factors"},
            "policy": "Authoritative archived 50-document PG-19 development. This is a post-selection diagnostic.",
            "task": TASK, "sha256": {str(path): shared.sha256(path) for path in (
                body / experiment.old.MANIFEST, experiment.PARENT / experiment.old.MANIFEST, ref,
                Path(__file__), *ARCHIVED.values())}}
    lock = REPORT / "protocol.json"
    if lock.exists() and base.read(lock) != plan:
        raise ValueError("The partial-row replay changed after registration")
    if not lock.exists():
        shared.save(lock, plan)
    return set(parent["tail_ids"]), set(candidate["tail_ids"]) - set(parent["tail_ids"])


@torch.inference_mode()
def run(devices):
    old_rows, new_rows = freeze()
    with patch.object(experiment.multi, "ROLE", ROLE):
        model = experiment.multi.load_multi(experiment.OUT / ROLE, devices)
    with patch.object(experiment.multi, "OUT", experiment.PARENT):
        _, original = load_codec(devices[0])
    current = model.get_input_embeddings()
    compiled = current.forward
    tokenizer = Tokenizer.from_file(str(experiment.PARENT / "tokenizer.json"))
    settings = shared.PROTOCOL
    inputs = list(shared.task_inputs(shared.TASKS[TASK], TASK, tokenizer, settings, settings, None))
    baseline = {name: index_scores(path) for name, path in ARCHIVED.items()}

    def conditioned(ids, mask):
        return torch.where(mask[ids][..., None], original(ids), compiled(ids))

    experiment.shared.save(REPORT / "roles.json", {"old_tail_rows": len(old_rows), "added_tail_rows": len(new_rows),
                           "mask_groups_disjoint": old_rows.isdisjoint(new_rows)})
    results = {}
    with shared.olmo_layer_rope(model):
        for name, ids in (("old_only", new_rows), ("new_only", old_rows)):
            mask = torch.zeros(model.config.vocab_size, dtype=torch.bool, device=devices[0])
            mask[list(sorted(ids))] = True
            with patch.object(current, "forward", lambda ids: conditioned(ids, mask)):
                scores = score_task(model, inputs, settings["logits_chunk"], True)
            output = REPORT / f"{name}.jsonl"
            shared.save(output, scores, lines=True)
            results[name] = shared.compare(ARCHIVED["parent"], output)
            print(name, results[name], flush=True)
    sides = {name: index_scores(REPORT / f"{name}.jsonl") for name in results}
    identifiers = sorted(baseline["parent"])
    if any(set(rows) != set(identifiers) for rows in (*baseline.values(), *sides.values())):
        raise ValueError("The documents in the four-arm contrast must match")
    interaction = sum(baseline["both"][i]["nll"] + baseline["parent"][i]["nll"]
                      - sides["old_only"][i]["nll"] - sides["new_only"][i]["nll"] for i in identifiers)
    shared.save(REPORT / "result.json", {"vs_parent": results, "both_vs_parent": shared.compare(*ARCHIVED.values()),
                "interaction_total_nll": interaction, "scope": "Only the selected rows use the original input codec."})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices", nargs=2, type=int, default=(1, 6))
    args = cli.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(set(args.devices)):
            lease = locks.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        run([torch.device(f"cuda:{gpu}") for gpu in args.devices])
