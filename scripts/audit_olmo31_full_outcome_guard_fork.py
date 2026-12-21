"""Replay one arithmetic guard fork on the already rejected BF16 full-outcome model."""

import argparse
from pathlib import Path

import torch

from scripts import fit_olmo31_full_outcome_transfer as fit

exp, io, trial = fit.exp, fit.io, fit.trial
KEY = "math-train-algebra-0702"
LOCK = exp.REPORT / "author_guard_fork_protocol.json"


def freeze(plan):
    if LOCK.exists():
        lock = trial.read(LOCK)
        for path, digest in lock["pins"].items():
            io.verify(path, digest)
        return lock
    before = exp.WORK / "guard_fixed_masked.json"
    after = exp.WORK / "candidate_author_raw.json"
    fixed = trial.read(before)["rows"]["math"][KEY]
    altered = trial.read(after)["rows"]["guard"]["math"][KEY]
    admission = trial.read(exp.REPORT / "admission.json")
    if (
        admission["qualified"]
        or KEY not in admission["guard_loss_ids"]
        or not fixed["pass"]
        or altered["pass"]
    ):
        raise ValueError("This causal audit is only for the frozen guard failure")
    n = next((i for i, (x, y) in enumerate(zip(fixed["tokens"], altered["tokens"])) if x != y), None)
    if n is None or n >= len(fixed["tokens"]) or n >= len(altered["tokens"]):
        raise ValueError("No true shared generated prefix before divergent action")
    pins = (
        Path(__file__),
        exp.LOCK,
        fit.LOCK,
        before,
        after,
        exp.REPORT / "candidate.json",
        exp.REPORT / "admission.json",
    )
    lock = {
        "pins": {str(p): io.sha(p) for p in pins},
        "id": KEY,
        "first_divergence_zero_based": n,
        "identical_generated_prefix": fixed["tokens"][:n],
        "original_anchor_action": fixed["tokens"][n],
        "actual_candidate_action": altered["tokens"][n],
        "audit": "On the exact already rejected candidate, same B8 guard batch and original question, replay the true common prefix then either the actual candidate action or the original correct anchor action. After that one differing step, release all choices. Exact rational answer and real EOS. No weighting, gate or blindness change.",
    }
    io.write_json(LOCK, lock)
    return lock


@torch.inference_mode()
def run(plan, lock, device):
    receipt = trial.read(exp.REPORT / "candidate.json")
    net, tok = exp.prior.prior.old.load_model(receipt["model"], device)
    prefix = lock["identical_generated_prefix"]
    positions = (lock["actual_candidate_action"], lock["original_anchor_action"])
    actual = trial.read(exp.WORK / "candidate_author_raw.json")["rows"]["guard"]["math"][KEY]
    known = trial.read(exp.WORK / "candidate_author_raw.json")["rows"]["guard"]["math"]
    result = {}
    for label, word in zip(("same_action_replay", "one_anchor_action"), positions, strict=True):
        queue = exp.prior.prior.old.native(
            net, tok, plan, plan["guard"]["math"], "math", None, forced={KEY: prefix + [word]}
        )
        for key, q in queue.items():
            if key == KEY:
                continue
            if (q["tokens"], q["finish"]) != (known[key]["tokens"], known[key]["finish"]):
                raise ValueError(f"Untouched author companion changed: {key}")
        outcome = queue[KEY]
        if label == "same_action_replay" and (outcome["tokens"], outcome["finish"]) != (
            actual["tokens"],
            actual["finish"],
        ):
            raise ValueError("Forcing the original candidate action changed its actual path")
        result[label] = outcome
    raw = exp.WORK / "author_guard_fork_raw.json"
    io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "rows": result})
    info = {
        "protocol_sha256": io.sha(LOCK),
        "raw_sha256": io.sha(raw),
        "first_divergence_zero_based": lock["first_divergence_zero_based"],
        "actions": {
            "actual_candidate": tok.decode([positions[0]], skip_special_tokens=False),
            "original_anchor": tok.decode([positions[1]], skip_special_tokens=False),
        },
        "outcomes": {
            k: {
                "math_strict": r["pass"],
                "finish": r["finish"],
                "n": len(r["tokens"]),
                "tail": r["text"][-220:],
            }
            for k, r in result.items()
        },
    }
    io.write_json(exp.REPORT / "author_guard_fork.json", info)
    print("author guard causal audit", info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:2")
    args = p.parse_args()
    plan = exp.freeze()
    Lock = freeze(plan)
    print("fork frozen", io.sha(LOCK), flush=True)
    run(plan, Lock, args.device)
