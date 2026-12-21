"""Write verified code-body transitions into a static Math3.1 FFN."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo31_body_at_signature as dose
from scripts import eval_olmo31_paired_format_readout as evaluation
from scripts import olmo31_fit_code_prefix_closed_loop as core
from scripts.ifeval_run import sha, verify, write_json

REPORT = dose.REPORT / "math_body_writeback"
WORK = dose.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
CASES = WORK / "demonstrations.json"
BUILD = REPORT / "construction.json"
READ = core.old.READ


def freeze():
    p = dose.freeze()
    original = core.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    group = dose.ladder.GROUPS[1]
    shape = p["shape"]["new"][group]
    original_dir = evaluation.REPORT / "new" / "math31"
    original_results = {}
    files = [Path(__file__), core.LOCK, dose.LOCK, dose.ROWS, evaluation.LOCK]
    for path in sorted(original_dir.glob(f"{group}_*.json")):
        a = READ(path)
        verify(evaluation.LOCK, a["protocol_sha256"])
        raw = Path(a["raw"])
        verify(raw, a["sha256"])
        files.extend((path, raw))
        original_results.update((r["id"], r) for r in READ(raw))
    registry = {q["case"]["id"]: q for q in READ(dose.ROWS)["math31"]}
    chosen = {}
    for k in dose.DOSES:
        active = {}
        for role in ("teacher", "self"):
            result = dose.REPORT / f"math31_{k}_{role}.json"
            receipt = READ(result)
            verify(dose.LOCK, receipt["protocol_sha256"])
            raw = Path(receipt["raw"])
            verify(raw, receipt["raw_sha256"])
            files.extend((result, raw))
            active[role] = receipt["outcomes"]
        if set(active["teacher"]) != set(active["self"]):
            raise ValueError("Verified same-dose causal results have different cases")
        for qid, score in active["teacher"].items():
            if (not score["correct"] or active["self"][qid]["correct"] or qid in chosen
                    or original_results[qid]["correct"]):
                continue
            row = registry[qid]
            seq = row["eligible"][str(k)]["teacher"]
            native = original_results[qid]["tokens"]
            pivot = next((i for i, (a, b) in enumerate(zip(seq, native)) if a != b), None)
            if pivot is None:
                continue
            chosen[qid] = {"case": row["case"], "prefix": seq, "pivot": pivot,
                           "width": shape["prompt_width"], "context": shape["context"], "cap": shape["cap"],
                           "body_dose": k, "declaration_len": len(row["seeds"]["signature"]),
                           "anchor_prefix": native[:pivot]}
    chosen = list(chosen.values())
    if len({q["case"]["family"] for q in chosen}) < 2:
        raise ValueError("Too few unrelated verified body transitions to construct a checkpoint")
    if p["fixed"]["math31"]["shards"] != original["source"]["shards"]:
        raise ValueError("The development preservation guards were captured for another Math3.1 anchor")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    core.old.SAVE(CASES, chosen)
    copy = ("source", "parameters", "broad_guards", "stops", "allowed_relative_frobenius",
            "allowed_guard_rms", "allowed_protection_changes", "axes", "rounds", "action_margin")
    plan = {k: original[k] for k in copy} | {
        "pins": {str(path): sha(path) for path in files},
        "cases_sha256": sha(CASES), "admission_reached": (3*len(chosen)+3)//4,
        "scope": "Choose the shortest verified Code3.1 body prefix for each failed Math3.1 development "
                 "function. Require the real same-dose Math continuation to fail and the Code prefix to "
                 "pass only after Math3.1 generates the remainder. Write the exact generated prefix "
                 "to the same bounded BF16 last FFN by closed-loop constraints. No seeded prompt is used "
                 "after physical construction. All original dose and guard bounds are inherited."
    }
    write_json(LOCK, plan)
    print("registered body paths", len(chosen), [q["body_dose"] for q in chosen], flush=True)
    return plan


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "construct"))
    ap.add_argument("--gpu", type=int, default=0)
    ns = ap.parse_args()
    p = freeze()
    if ns.action == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (core.old.OLD.linear.WORK.parent / f"cuda{ns.gpu}.lease").open("a") as lease, patch.multiple(
                core, REPORT=REPORT, WORK=WORK, LOCK=LOCK, CASES=CASES, BUILD=BUILD):
            fcntl.flock(lease, fcntl.LOCK_EX)
            d = torch.device(f"cuda:{ns.gpu}")
            torch.cuda.set_device(d)
            torch.backends.cuda.matmul.allow_tf32 = False
            core.construct(p, d)
