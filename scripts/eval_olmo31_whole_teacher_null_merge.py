"""Prospective unused MATH/program/IFEval evaluation for the whole-donor null map."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import eval_olmo31_reachable_fork_merge as evaluator
from scripts import olmo31_reachable_fork_merge as paths
from scripts import olmo31_whole_teacher_null_merge as exp

io, trial = exp.io, exp.trial
LOCK = exp.REPORT / "independent_protocol.json"
SEED = 202612211948
PROGRAMS = (
    ("verpin_sends", "For every positive value, output the distance to the next equal value farther right. Output zero when it has no later match, or when its value is not positive.", [("[3,0,3,-2,3,-2]", "[2,0,2,0,0,0]"), ("[1,1,1,1]", "[1,1,1,0]"), ("[]", "[]")], "out=[0]*len(xs)\n    nearest={}\n    for i in range(len(xs)-1,-1,-1):\n        x=xs[i]\n        if x>0 and x in nearest: out[i]=nearest[x]-i\n        nearest[x]=i\n    return out"),
    ("kaldrim_center", "Return the shortest contiguous slice containing all occurrences of the smallest integer. Return an empty list for empty input.", [("[8,1,9,1,4]", "[1,9,1]"), ("[-2,2,4]", "[-2]"), ("[]", "[]")], "a=[i for i,x in enumerate(xs) if x==min(xs)]\n    return xs[a[0]:a[-1]+1] if a else []"),
    ("zumir_queues", "Give each string a score equal to the total lengths of earlier nonempty strings starting with the same character. Empty strings always receive zero.", [("['aa','ab','be','a','bb','']", "[0,2,0,4,2,0]"), ("['x','xx','x']", "[0,1,3]"), ("[]", "[]")], "a={}\n    out=[]\n    for s in xs:\n        score=a.get(s[:1],0) if s else 0\n        out.append(score)\n        if s: a[s[0]]=score+len(s)\n    return out"),
    ("tarven_negate", "Remove each strictly positive integer that has already appeared among the preceding two input positions. Leave all other entries untouched and keep order.", [("[3,3,1,3,-1,-1,3]", "[3,1,-1,-1,3]"), ("[1,2,3,1]", "[1,2,3,1]"), ("[]", "[]")], "return [x for i,x in enumerate(xs) if x<=0 or x not in xs[max(0,i-2):i]]"),
    ("pavrill_savings", "Give output x minus the nearest smaller prior value for each x. A nearest prior value is the one with largest input index. If no smaller prior value exists, output zero.", [("[4,5,2,3,5,1]", "[0,1,0,1,2,0]"), ("[-1,-1,0]", "[0,0,1]"), ("[]", "[]")], "return [next((x-y for y in reversed(xs[:i]) if y<x),0) for i,x in enumerate(xs)]"),
    ("fervil_tallies", "Return strings that have appeared at least twice and are shorter than some string occurring between their first and last appearances. Keep ordered by first appearance.", [("['a','long','a','bb','Q','bb']", "['a']"), ("['abc','long','abc','z','l','z']", "['abc']"), ("['a','a']", "[]")], "result=[]\n    for x in dict.fromkeys(xs):\n        i=xs.index(x)\n        j=len(xs)-1-xs[::-1].index(x)\n        if any(len(y)>len(x) for y in xs[i+1:j]): result.append(x)\n    return result"),
    ("selvar_offsets", "Replace every negative number in the input by its original zero-based index. Then return all values occurring an odd number of times, with one copy per value in first appearance order.", [("[-1,4,0,-2,3,4,7]", "[7]"), ("[-1,-1,3,2]", "[0,1,3,2]"), ("[]", "[]")], "a=[i if x<0 else x for i,x in enumerate(xs)]\n    return [v for v in dict.fromkeys(a) if a.count(v)%2]"),
    ("grenul_layers", "For every index, give the length of the longest contiguous nondecreasing suffix of the array prefix ending there. A position alone has length one.", [("[2,3,3,1,2,1]", "[1,2,3,1,2,1]"), ("[5,4,3]", "[1,1,1]"), ("[]", "[]")], "out=[]\n    for i,x in enumerate(xs):\n        out.append(out[-1]+1 if i and xs[i-1]<=x else 1)\n    return out"),
    ("norstil_bridges", "Count disjoint neighboring pairs encountered left to right whose integers have opposite signs. Once a pair is counted advance past both values. Zero has neither sign.", [("[1,-2,-3,2,5,-4,0]", "3"), ("[0,2,-1,5]", "1"), ("[0,0]", "0")], "i=n=0\n    while i+1<len(xs):\n        if xs[i]*xs[i+1]<0: n+=1; i+=2\n        else: i+=1\n    return n"),
    ("ashvel_streak", "Return the sum of every even integer whose immediately preceding contiguous run of odd integers has length at least two. An intervening even number starts a new run.", [("[1,3,2,5,7,9,4,6]", "6"), ("[-1,-3,-2]", "-2"), ("[2,4,7,2]", "0")], "run=total=0\n    for x in xs:\n        if x%2: run+=1\n        else:\n            if run>=2: total+=x\n            run=0\n    return total"),
)


def priority(key):
    return hashlib.sha256(f"{SEED}/{key}".encode()).digest()


def freeze(plan):
    if LOCK.exists():
        d = trial.read(LOCK)
        for file, digest in d["pins"].items():
            io.verify(Path(file), digest)
        return d
    older, long = trial.long.freeze()
    parent = exp.REPORT.parents[3]
    prior = set(parent.rglob("protocol.json")) | set(parent.rglob("independent_protocol.json"))
    prior.update(exp.native.REF.REPORT.glob("if_*/protocol.json"))
    historic = list(older["dataset"]["math"]) + list(exp.native.external.freeze()["dataset"]["math"]) + long["cases"]
    if_used = set()
    for f in prior:
        for q in evaluator.collect(trial.read(f)):
            key = q.get("id", "")
            if "/" in key and "question" in q and "gold" in q:
                historic.append(q)
            if isinstance(q.get("key"), int) and "instruction_id_list" in q:
                if_used.add(q["key"])
    for group in ("author_check", "guard"):
        historic += plan[group].get("math", [])
    tokenizer_file = Path(plan["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_file))
    limits = older | {"dataset": older["dataset"] | {"math": historic}}
    first, pin_a = trial.long.selection.fresh_math(tok, limits)
    second, pin_b = trial.long.selection.fresh_math(tok, limits | {"dataset": limits["dataset"] | {"math": historic + first}})
    math = first + second
    code = []
    for name, question, cases, body in PROGRAMS:
        header = f"def {name}(xs):\n"
        assertions = [f"assert {name}({test}) == {expect}" for test, expect in cases]
        if check(header + "    " + body, assertions) != "pass":
            raise ValueError(f"Fresh benign program reference failed: {name}")
        text = f"# {question}\n# Example: {assertions[0]}\n" + header
        code.append({"id": name, "question": question, "prompt": text, "tests": assertions,
                     "input_ids": tok.encode(text, add_special_tokens=False).ids})
    config = trial.read(io.DIRECT_CONFIG)
    _, split = io.dataset_split(config["dataset"])
    file_if = Path(config["dataset"]["path"])
    pool = {q["key"]: q for q in map(json.loads, file_if.read_text().splitlines())}
    keys = sorted(set(split["holdout"]) - if_used, key=lambda q: priority(f"if/{q}"))[:12]
    instructions = [dict(pool[k], id=str(k)) for k in keys]
    for q in instructions:
        q["model_prompt"] = "Follow the instruction and give your response.\n\n" + q["prompt"] + "\n"
        q["input_ids"] = tok.encode(q["model_prompt"], add_special_tokens=False).ids
    cohorts = {"math": math, "code": code, "ifeval": instructions}
    fit_ids = {tuple(q["input_ids"]) for label in ("author_fit", "author_check", "guard")
               for rows in plan[label].values() for q in rows}
    blind_ids = {tuple(q["input_ids"]) for rows in cohorts.values() for q in rows}
    if fit_ids & blind_ids or len(blind_ids) != 38:
        raise ValueError("Fresh independent panel has a prompt collision or invalid count")
    for role, model in plan["models"].items():
        target = Tokenizer.from_file(str(Path(model["path"]) / "tokenizer.json"))
        for rows in cohorts.values():
            for q in rows:
                if target.encode(q.get("model_prompt", q["prompt"]), add_special_tokens=False).ids != q["input_ids"]:
                    raise ValueError(f"Independent native input mismatch: {role}/{q['id']}")
    pins = prior | pin_a | pin_b | {Path(__file__), exp.LOCK, Path(evaluator.__file__), tokenizer_file, file_if, io.DIRECT_CONFIG}
    results = {
        "pins": {str(f): io.sha(f) for f in sorted(pins)}, "cohorts": cohorts, "seed": SEED, "resample": 10000,
        "roles": evaluator.ROLES, "parent_fresh_protocol_excluded": str(evaluator.LOCK),
        "criterion": (
            "Prior independent gate exactly: strict correct math with EOS, true code execution, two-domain "
            "equal weight paired lower 95% above the original anchor, equal-dose control, and the maximum "
            "complete teacher chosen anew each draw. Strict IFEval must preserve all original passed items."
        ),
    }
    io.write_json(LOCK, results)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "summarize"))
    cli.add_argument("--device", default="cuda:4")
    cli.add_argument("--roles", nargs="+", default=evaluator.ROLES, choices=evaluator.ROLES)
    args = cli.parse_args()
    plan = exp.freeze()
    panel = freeze(plan)
    print("new blind frozen", io.sha(LOCK), {d: len(q) for d, q in panel["cohorts"].items()}, flush=True)
    if args.action != "freeze":
        verdict = trial.read(exp.REPORT / "candidate_author.json")
        control = trial.read(exp.REPORT / "shuffled_author.json")
        if not verdict["qualified"] or control["original_guard_losses"]:
            raise ValueError("Frozen author requirements prohibit opening independent scores")
        with patch.multiple(paths, REPORT=exp.REPORT, WORK=exp.WORK, LOCK=exp.LOCK), patch.object(evaluator, "LOCK", LOCK), patch.object(evaluator, "SEED", SEED):
            if args.action == "run":
                evaluator.run(plan, panel, args.roles, args.device)
            else:
                evaluator.summarize(panel)
