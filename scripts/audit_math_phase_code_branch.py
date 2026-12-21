"""Cross Code and phase-student weights with both real MBPP initialization prefixes."""

import argparse
import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import load_rows, prompt
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_revision as pilot
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_phase_transfer as phase
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_content_circuit_code_replay import CASE, CHOICES, conditional_logprob, find_prefix


def run(device):
    phase.protocol(read_json(phase.PLAN))
    student = read_json(phase.SCORES)
    verify(phase.ARTIFACT / "fusion.json", student["model_manifest_sha256"])
    verify(phase.LOCK, student["lock_sha256"])
    code_cfg = read_json(diagnostic.PLAN)
    code_output = Path(code_cfg["code_reference"]) / "diag.jsonl"
    student_output = phase.WORKSPACE / "results/generation" / phase.NAME / "diag.jsonl"
    prefixes = {
        "code": find_prefix(code_output, code_cfg["code_reference_sha256"]["diag.jsonl"]),
        "student": find_prefix(student_output, student["output_sha256"]),
    }
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tokenizer = Tokenizer.from_file(settings["tokenizer"])
    row = next(r for r in load_rows("mbpp_diag") if r["id"] == CASE)
    base_prompt, _ = prompt(row, settings)
    context = {name: base_prompt + response for name, response in prefixes.items()}
    token_context = {name: phase.ids(tokenizer, text) for name, text in context.items()}
    choices = {name: phase.ids(tokenizer, text) for name, text in CHOICES.items()}
    for name, prefix in context.items():
        for choice, text in CHOICES.items():
            if phase.ids(tokenizer, prefix + text) != token_context[name] + choices[choice]:
                raise ValueError("Initialization has an unstable tokenization boundary")
    scores = {}
    for name, path in (("code", pilot.MODELS / "olmo-code"), ("student", phase.ARTIFACT)):
        model = load_model(path, device)
        with olmo_layer_rope(model, enabled=True):
            scores[name] = {
                origin: conditional_logprob(model, prefix, choices, tokenizer)
                for origin, prefix in token_context.items()
            }
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(name, scores[name], flush=True)
    write_json(REPORTS / "math_phase_code_branch.json", {
        "posthoc_case": CASE, "phase_lock_sha256": sha(phase.LOCK), "script_sha256": sha(__file__),
        "trajectories_sha256": {"code": sha(code_output), "student": sha(student_output)},
        "prefixes": context, "candidate_tokens": choices, "scores_by_weights_and_prefix": scores,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args().device)
