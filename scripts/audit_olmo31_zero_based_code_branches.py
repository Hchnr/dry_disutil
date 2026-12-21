"""Control the index origin of the boundary-operator audit."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import audit_olmo31_functional_code_branches as shifted
from scripts.ifeval_run import sha, verify, write_json

old = shifted.old
REPORT = shifted.REPORT / "zero_based_runs"
WORK = shifted.WORK / "zero_based_runs"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"


def scaffold(q, label):
    named = "start" if label == shifted.LABELS[0] else "edges"
    arg = q["question"].split("(", 1)[1].split(")", 1)[0]
    predicates = {"signal_edges": "x is True", "slot_edges": "x == 1",
                  "green_edges": "x == 'g'", "warm_edges": "x > 0"}
    return (f"    {named} = []\n    state = [False] + [{predicates[q['pair']]} for x in {arg}] + [False]\n"
            f"    for i in range(len({arg})):\n        if state[i + 1] and not state[i + ")


def freeze():
    baseline = shifted.freeze()
    if LOCK.exists():
        plan = old.READ(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    tok = Tokenizer.from_file(str(Path(baseline["sources"]["anchor"]["path"]) / "tokenizer.json"))
    teacher_tok = Tokenizer.from_file(str(Path(baseline["sources"]["code31"]["path"]) / "tokenizer.json"))
    result = []
    for q in old.READ(old.CASES):
        if q["family"] != "runs":
            continue
        item = {k: v for k, v in q.items() if k != "arms"}
        item["forks"] = {}
        for label in shifted.LABELS:
            source = scaffold(item, label)
            prefix = tok.encode(source, add_special_tokens=False).ids
            ids = []
            for number in ("0", "2"):
                full = tok.encode(source + number, add_special_tokens=False).ids
                if full[:-1] != prefix or full != teacher_tok.encode(source + number, add_special_tokens=False).ids:
                    raise ValueError("The controlled decision is not a single native numeral")
                ids.append(full[-1])
                if check(item["question"] + source + number, item["tests"]) == "pass":
                    raise ValueError("Incomplete prefix passes benchmark tests")
            item["forks"][label] = {"start": prefix, "candidate": ids,
                                   "role": 0 if item["variant"] == "start" else 1}
        f = item["forks"][shifted.LABELS[0]]
        item["arms"] = {l: item["forks"][l]["start"] for l in shifted.LABELS} | {
            "correct_operator": f["start"] + [f["candidate"][f["role"]]],
            "opposite_operator": f["start"] + [f["candidate"][1 - f["role"]]],
        }
        result.append(item)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    old.SAVE(CASES, result)
    pins = (Path(__file__), shifted.LOCK, old.LOCK, old.CASES, shifted.REPORT / "result.json")
    plan = baseline | {"pins": {str(p): sha(p) for p in pins}, "cases_sha256": sha(CASES),
                       "scope": "The first sentinel scaffold iterated one-based while the specification returns "
                                "zero-based indices. Keep the same tests/pairs/model and run the zero-based "
                                "loop before changing a single predecessor/successor numeral. Record both "
                                "matched variable spellings and both forced functional branches. This is a "
                                "follow-up diagnostic after inspecting shifted outputs, not a new holdout."}
    write_json(LOCK, plan)
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "report", *old.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    with patch.multiple(shifted, LOCK=LOCK, WORK=WORK, REPORT=REPORT, CASES=CASES):
        for action in args.actions:
            if action == "freeze":
                print(sha(LOCK), flush=True)
            elif action == "report":
                shifted.summarize(p)
            else:
                with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
                    fcntl.flock(lease, fcntl.LOCK_EX)
                    device = torch.device(f"cuda:{args.gpu}")
                    torch.cuda.set_device(device)
                    torch.backends.cuda.matmul.allow_tf32 = False
                    shifted.run(p, action, device)
