"""Check cold unforced source rollouts from the reconstructed readout weights."""

import argparse
import fcntl
from pathlib import Path

import torch

from scripts import eval_olmo31_native_math_holdout as author
from scripts import olmo31_minimum_shared_readout as core
from scripts.ifeval_run import sha, verify, write_json

long = core.long


def freeze():
    base, plan, data, built, _ = core.freeze()
    physical = long.READ(core.MODELS)
    verify(core.LOCK, physical["protocol_sha256"])
    verify(core.RESULT, physical["construction_sha256"])
    files = (Path(__file__), core.LOCK, core.RESULT, core.MODELS, long.BUILD, long.track.ROWS)
    expected = {"pins": {str(f): sha(f) for f in files},
                "scope": "Cold original complete math and code source policies. Compare each candidate "
                         "action sequence and original stopping reason against the registered source. "
                         "This development check cannot update an already frozen fit or holdout."}
    lock = core.REPORT / "source_rollout_protocol.json"
    if lock.exists() and long.READ(lock) != expected:
        raise ValueError("Cold source protocol changed")
    if not lock.exists():
        write_json(lock, expected)
    return base, plan, data, built, physical, lock


def trajectory_comparison(candidate, reference, *, is_code=False):
    outcomes = {}
    for group, rows in candidate.items():
        before = {r["id"]: r for r in reference[group]}
        after = {r["id"]: r for r in rows}
        if before.keys() != after.keys():
            raise ValueError("Cold and original source record IDs differ")
        protected = [k for k, r in before.items() if r["strict"] and (not is_code or r["strict_format"])]
        decisions = {k: (r["tokens"], r["finish"]) == (after[k]["tokens"], after[k]["finish"])
                     for k, r in before.items()}
        outcomes[group] = {"reference_strict": len(protected), "cases": len(rows),
                           "exact": sum(decisions.values()),
                           "protected_exact": sum(decisions[k] for k in protected)}
    return outcomes


@torch.inference_mode()
def run(base, plan, data, built, physical, lock, role, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = long.parent.study.load(base, physical["models"][role], device)
    maths, grades = long.score_on_source(model, tok, base, plan, data)
    code, score = long.source_code(model, tok, base)
    math_source = {g: long.READ(ref["raw"]) for g, ref in data["data"].items()}
    code_source = long.READ(built["source_code_raw"])
    raw = core.WORK / f"{role}_cold_source.json"
    long.SAVE(raw, {"math": maths, "code": code})
    result = {
        "protocol_sha256": sha(lock), "physical_sha256": sha(core.MODELS),
        "math": trajectory_comparison(maths, math_source),
        "code": trajectory_comparison(code, code_source, is_code=True),
        "math_grades": grades, "code_grades": score, "raw": str(raw), "raw_sha256": sha(raw),
    }
    write_json(core.REPORT / f"{role}_cold_source.json", result)
    print(role, {key: result[key] for key in ("math", "code")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*core.ROLES, "register"))
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    base, plan, data, built, physical, lock = freeze()
    if args.role == "register":
        p = author.freeze()
        for role in core.ROLES:
            author.register(p, role, core.MODELS, sha(core.MODELS), role)
    else:
        lockfile = long.parent.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lockfile.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            run(base, plan, data, built, physical, lock, args.role, args.gpu)
