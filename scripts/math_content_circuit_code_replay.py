"""Read-only replay of the MBPP initialization error found in the late V/O swap."""

import argparse
import gc
import json
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import load_rows, prompt
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_content_circuit as circuit
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

CASE = "mbpp-val-540"
CHOICES = {"from_length": " n\n", "from_zero": " 0\n"}
OUT = REPORTS / "math_content_circuit_code_replay.json"


def find_prefix(path, expected):
    verify(path, expected)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    response = next(row["text"] for row in rows if row["id"] == CASE)
    boundary = re.search(r"\n[ \t]+min[ \t]*=", response)
    if boundary is None:
        raise ValueError(f"expected initialization missing in {path}")
    return response[: boundary.end()]


@torch.inference_mode()
def conditional_logprob(model, prefix, choices, tokenizer):
    scores, first_scores = {}, {}
    first_split = next(i for i, pair in enumerate(zip(*choices.values())) if len(set(pair)) > 1)
    for choice, ids in choices.items():
        sequence = torch.tensor([prefix + ids], device=model.device)
        result = model(sequence, use_cache=False, logits_to_keep=len(ids) + 1)
        values = result.logits[0, :-1].float().log_softmax(-1)
        selected = values.gather(1, sequence[0, -len(ids) :, None])
        scores[choice] = float(selected.sum())
        first_scores[choice] = float(selected[first_split])
    return {
        "sequence_logprob": scores,
        "log_odds_length_vs_zero": scores["from_length"] - scores["from_zero"],
        "first_distinct_token_log_odds_length_vs_zero": first_scores["from_length"]
        - first_scores["from_zero"],
        "top_choice_at_first_divergence": tokenizer.decode([int(values[first_split].argmax())]),
    }


def run(device):
    cfg = read_json(circuit.PLAN)
    circuit.freeze(cfg)
    teachers = read_json(diagnostic.SCORES)["output_hashes"]
    sources = {
        "olmo-code": Path(read_json(diagnostic.PLAN)["code_reference"]) / "diag.jsonl",
        "olmo-math31": diagnostic.OUT / "olmo-math31/diag.jsonl",
        cfg["candidate"]: circuit.ROOT / "results/generation" / cfg["candidate"] / "diag.jsonl",
    }
    teachers[cfg["candidate"]] = {"diag.jsonl": read_json(circuit.SCORES)["raw_output_sha256"]}
    gen = read_json(circuit.teachers.baseline.GENERATION)
    tok = Tokenizer.from_file(gen["tokenizer"])
    row = next(row for row in load_rows("mbpp_diag") if row["id"] == CASE)
    original, _ = prompt(row, gen)
    contexts = {
        name: original + find_prefix(path, teachers[name]["diag.jsonl"]) for name, path in sources.items()
    }
    ids = {name: tok.encode(text, add_special_tokens=False).ids for name, text in contexts.items()}
    choices = {k: tok.encode(v, add_special_tokens=False).ids for k, v in CHOICES.items()}
    models = {
        **{name: circuit.teachers.MODELS / name for name in cfg["teachers"]},
        **{name: circuit.artifact(name) for name in circuit.variants(cfg)},
    }
    results = {}
    for alias, folder in models.items():
        model = load_model(folder, device)
        with olmo_layer_rope(model):
            results[alias] = {
                name: conditional_logprob(model, prefix, choices, tok) for name, prefix in ids.items()
            }
        print(alias, results[alias], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write_json(
        OUT,
        {
            "descriptive_posthoc_case": CASE,
            "candidate_changed": False,
            "lock_sha256": sha(circuit.LOCK),
            "real_prefix_output_sha256": {name: sha(path) for name, path in sources.items()},
            "prefixes": contexts,
            "target_token_ids": choices,
            "models": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:4")
    run(parser.parse_args().device)
