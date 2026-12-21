"""Attribute the recovered recurrence to context and copied SwiGLU components."""

import argparse
import json

import torch
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights
from drydistill.generation import load_rows, prompt
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_channel_swap as channel
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_phase_the_let as phase
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

CASE = "mbpp-val-529"
OUT = REPORTS / "math_code_channel_recurrence.json"


def completion_trace(path, expected):
    verify(path, expected)
    return next(row["text"] for row in (json.loads(line) for line in path.read_text().splitlines())
                if row["id"] == CASE)


def score_pair(model, tok, prefix, choices):
    paths = [tok.encode(prefix + candidate, add_special_tokens=False).ids for candidate in choices]
    first = next(i for i, (a, b) in enumerate(zip(*paths, strict=False)) if a != b)
    if not tok.decode(paths[0][:first], skip_special_tokens=False).startswith(prefix):
        raise ValueError("The scoring prefix did not survive BPE tokenization")
    records = []
    first_argmax = None
    for path in paths:
        ids = torch.tensor([path], device=model.device)
        length = len(path) - first
        logits = model(ids, use_cache=False, logits_to_keep=length + 1).logits[0, :-1].float()
        scores = logits.log_softmax(dim=-1).gather(1, ids[0, first:, None]).flatten()
        if first_argmax is None:
            first_argmax = int(logits[0].argmax())
        records.append({
            "first_token": tok.decode([path[first]], skip_special_tokens=False),
            "first_log_probability": float(scores[0]), "mean_log_probability": float(scores.mean()),
            "sum_log_probability": float(scores.sum()),
        })
    return {
        "first_gap_correct_minus_wrong": records[0]["first_log_probability"] - records[1]["first_log_probability"],
        "continuation_gap_per_token": records[0]["mean_log_probability"] - records[1]["mean_log_probability"],
        "argmax_at_branch": tok.decode([first_argmax], skip_special_tokens=False),
        "correct": records[0], "wrong": records[1],
    }


@torch.inference_mode()
def run(device):
    cfg = read_json(channel.PLAN)
    channel.freeze(cfg)
    anchor_folder = channel.anchor_path(cfg)
    candidate_folder = channel.ARTIFACTS / cfg["candidate"]
    verify(candidate_folder / "fusion.json", read_json(channel.SCORES)["candidate_manifest_sha256"])
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    row = next(r for r in load_rows("mbpp_diag") if r["id"] == CASE)
    root, _ = prompt(row, settings)
    anchor_trace = phase.ROOT / "results/generation" / cfg["anchor"] / "diag.jsonl"
    candidate_trace = channel.ROOT / "results/generation" / cfg["candidate"] / "diag.jsonl"
    raw = {
        "anchor": completion_trace(anchor_trace, read_json(anchor_trace.with_suffix(".done.json"))["sha256"]),
        "full": completion_trace(candidate_trace, read_json(channel.SCORES)["raw_output_sha256"]),
    }
    recurrence = (" jacobsthal_lucas(n - 1) + 2 * jacobsthal_lucas(n - 2)",
                  " 2 * jacobsthal_lucas(n - 1) + jacobsthal_lucas(n - 2)")
    tests = {
        "hint": (root + "# Hint: Use the formula:",
                 (" J(n) = J(n-1) + 2*J(n-2)", " J(n) = 2*J(n-1) + J(n-2)")),
        **{f"return_under_{name}_prefix": (root + text.rsplit("\n        return", 1)[0] + "\n        return",
                                        recurrence) for name, text in raw.items()},
    }
    model = load_model(anchor_folder, device)
    params = dict(model.named_parameters())
    keys = channel.tensor_keys(cfg)
    original = {key: params[key].clone() for key in keys}
    donor = Weights(candidate_folder)
    moved = {key: donor.tensor(key, device) for key in keys}
    results = {}
    with olmo_layer_rope(model, enabled=True):
        for label, components in (("anchor", ()), ("gate_and_up", keys[:2]), ("down", keys[2:]), ("full", keys)):
            for key in keys:
                params[key].copy_(moved[key] if key in components else original[key])
            results[label] = {name: score_pair(model, tok, context, pair) for name, (context, pair) in tests.items()}
            print(label, {name: r["first_gap_correct_minus_wrong"] for name, r in results[label].items()}, flush=True)
    write_json(OUT, {
        "case": CASE, "descriptive_posthoc_only": True, "script_sha256": sha(__file__),
        "channel_lock_sha256": sha(channel.LOCK), "anchor_trajectory_sha256": sha(anchor_trace),
        "candidate_trajectory_sha256": sha(candidate_trace), "tests": tests, "scores": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:7")
    run(parser.parse_args().device)
