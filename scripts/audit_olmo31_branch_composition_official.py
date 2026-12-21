"""Apply the fixed four-layer intervention to archived official code prompts."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo31_branch_composition as composition
from scripts import eval_olmo31_ffn_tie_replication as official
from scripts.ifeval_run import sha, verify, write_json

previous, old = composition.previous, composition.old
REPORT = composition.REPORT / "official"
WORK = previous.WORK / "composition_official"
LOCK = REPORT / "protocol.json"
FORMATS = ("code_completion", "code_closed")


def freeze():
    base, physical = composition.freeze(), official.freeze()
    if LOCK.exists():
        plan = old.READ(LOCK)
        for path, expected in plan["pins"].items():
            verify(Path(path), expected)
        for mode in FORMATS:
            verify(WORK / f"{mode}.json", plan["cases"][mode])
        return plan
    archive = official.READ(official.CASES)
    endpoints = {"anchor": "math31", "code31": "code"}
    for role, name in endpoints.items():
        a, b = physical["sources"][name], base["sources"][role]
        if a["path"] != b["path"] or a["shards"] != b["shards"]:
            raise ValueError("Official comparison uses a different teacher")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    pins = [Path(__file__), composition.LOCK, official.LOCK, official.CASES]
    signatures, counts, excluded = {}, {}, {}
    for mode in FORMATS:
        outcomes = {}
        for role, key in endpoints.items():
            proof = official.REPORT / f"{key}_{mode}.json"
            rec = official.READ(proof)
            verify(official.LOCK, rec["protocol_sha256"])
            path = Path(rec["raw"])
            verify(path, rec["raw_sha256"])
            pins.extend((proof, path))
            outcomes[role] = {q["id"]: q for q in official.READ(path)["rows"]}
        rows = archive[mode]
        width = (max(len(q["input_ids"]) for q in rows) + 63) // 64 * 64
        cap = physical["limits"][mode]
        context = (width + cap + 127) // 128 * 128
        found, skipped = [], []
        for q in rows:
            ident = q["id"]
            native = {r: v[ident] for r, v in outcomes.items()}
            if native["anchor"]["correct"] or not native["code31"]["correct"]:
                continue
            pair = previous.make_case(q, mode+"/"+ident, mode, "anchor", "code31", native, cap, width, context)
            if pair is None:
                skipped.append(ident)
            else:
                found.append(pair)
        path = WORK / f"{mode}.json"
        old.SAVE(path, found)
        signatures[mode], counts[mode], excluded[mode] = sha(path), len(found), skipped
    plan = base | {"pins": {str(p): sha(p) for p in pins}, "cases": signatures,
                   "counts": counts, "excluded_no_cached_fork": excluded,
                   "scope": "All reviewed archived official HumanEval prompts where Code3.1 alone passed. "
                            "Keep the same four FFN depths, one/four shared positions, reverse direction and "
                            "incomplete longer-token controls. Preserve original scoring format and teacher traces."}
    write_json(LOCK, plan)
    print(counts, "zero or absent pivot excluded", excluded, sha(LOCK), flush=True)
    return plan


def run(plan, mode, device):
    cases = WORK / f"{mode}.json"
    verify(cases, plan["cases"][mode])
    if not plan["counts"][mode]:
        return
    with (
        patch.multiple(composition, REPORT=REPORT, LOCK=LOCK),
        patch.object(previous, "CASES", cases),
        patch.object(old, "GROUP", mode),
    ):
        composition.run(plan, "anchor", device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", *FORMATS))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        else:
            with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                dev = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(dev)
                torch.backends.cuda.matmul.allow_tf32 = False
                run(p, action, dev)
