"""Separate the first token from the rest of two answer-phase continuations."""

import argparse

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_phase_transfer as phase
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

OLD_LOCK = REPORTS / "math_content_circuit_lock.json"
LOCK = REPORTS / "math_phase_continuation_audit_lock.json"
OUT = REPORTS / "math_phase_continuation_audit.json"


def freeze():
    verify(OLD_LOCK, "4c388fc92fd1383e0db9e7cf80bb90324651eed1844152b0ca02f704f462eea6")
    current = phase.protocol(read_json(phase.PLAN))
    old = read_json(OLD_LOCK)
    original = old["choices"]
    answer, review = original["answer"], original["verify"]
    if answer[0] != review[0] or len(answer) != len(review):
        raise ValueError("The contrast needs symmetric lengths and a shared newline")
    tokenizer = Tokenizer.from_file("data/models/olmo-code/tokenizer.json")
    previous = [
        [sample["phases"][key] + [answer[0]] for key in ("solved", "unfinished")]
        for sample in old["samples"] if sample["row"]["task"] == "gsm_diag"
    ]
    canonical = [
        [phase.ids(tokenizer, tokenizer.decode(prefix, skip_special_tokens=False)) for prefix in pair]
        for pair in previous
    ]
    forward_only = {
        "same_question_different_progress": canonical,
        "same_question_previous_token_split": previous,
        "same_work_different_question": current["inputs"]["independent"],
    }
    frozen = {
        "earlier_phase_lock_sha256": sha(OLD_LOCK),
        "paired_question_lock_sha256": sha(phase.LOCK),
        "script_sha256": sha(__file__),
        "inputs": forward_only,
        "continuations": {"answer": answer[1:], "review": review[1:]},
        "evaluation_only": True,
    }
    if LOCK.exists() and read_json(LOCK) != frozen:
        raise ValueError("The phase-continuation audit changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, frozen)
    return frozen


def phrase_logprob(model, prefix, suffix):
    ids = torch.tensor([prefix + suffix], device=model.device)
    target = ids[0, -len(suffix):]
    out = model(ids, use_cache=False, logits_to_keep=len(suffix) + 1)
    scores = out.logits[0, :-1].float().log_softmax(dim=1)
    return scores.gather(1, target[:, None]).flatten()


@torch.inference_mode()
def run(device):
    frozen = freeze()
    tokenizer = Tokenizer.from_file("data/models/olmo-code/tokenizer.json")
    suffixes = frozen["continuations"]
    for design, pairs in frozen["inputs"].items():
        if design == "same_question_previous_token_split":
            continue
        for pair in pairs:
            for prefix in pair:
                for suffix in suffixes.values():
                    text = tokenizer.decode(prefix + suffix, skip_special_tokens=False)
                    if phase.ids(tokenizer, text) != prefix + suffix:
                        raise ValueError("Continuation is unstable under the original tokenizer")
    result = {}
    for teacher in ("code", "math31"):
        model = phase.load(teacher, device)
        groups = {}
        with olmo_layer_rope(model, enabled=True):
            for design, pairs in frozen["inputs"].items():
                rows = []
                for pair in pairs:
                    entry = {}
                    for state, prefix in zip(("solved", "unfinished"), pair, strict=True):
                        answer, review = (phrase_logprob(model, prefix, suffix) for suffix in suffixes.values())
                        contrast = answer - review
                        entry[state] = {
                            "answer_per_token": answer.tolist(), "review_per_token": review.tolist(),
                            "first_token_gap": float(contrast[0]),
                            "full_phrase_gap_per_token": float(contrast.mean()),
                            "after_first_gap_per_token": float(contrast[1:].mean()),
                        }
                    rows.append(entry)
                metrics = ("first_token_gap", "full_phrase_gap_per_token", "after_first_gap_per_token")
                groups[design] = {
                    "mean_solved_minus_unfinished": {
                        metric: sum(x["solved"][metric] - x["unfinished"][metric] for x in rows) / len(rows)
                        for metric in metrics
                    },
                    "rows": rows,
                }
        result[teacher] = groups
        print(teacher, {name: x["mean_solved_minus_unfinished"] for name, x in groups.items()}, flush=True)
        del model
        torch.cuda.empty_cache()
    write_json(OUT, {"lock_sha256": sha(LOCK), "results": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args().device)
