"""Run a new locked standalone outcome panel only after the author gate."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import olmo31_reachable_fork_merge as exp

io, trial, native = exp.io, exp.trial, exp.native
LOCK = exp.REPORT / "independent_protocol.json"
SEED = 202612210829
TEACHERS = ("code31", "math31", "if_teacher")
ROLES = ("fixed_masked", *TEACHERS, "candidate", "shuffled")
PROGRAMS = (
    ("pinvor_pick", "Return the latest index attaining the smallest nonnegative integer, or -1 if there is none.", [("[4,1,1,-1,4]", "2"), ("[-3,-1]", "-1"), ("[0,0]", "1")], "return -min((x,-i) for i,x in enumerate(xs) if x>=0)[1] if any(x>=0 for x in xs) else -1"),
    ("lunver_runs", "Return lengths of maximal contiguous runs of integers divisible by three, in order.", [("[3,6,2,9,1,3,0,0]", "[2,1,3]"), ("[1,4]", "[]"), ("[]", "[]")], "out=[]\n    n=0\n    for x in list(xs)+[1]:\n        if x%3==0: n+=1\n        elif n: out.append(n); n=0\n    return out"),
    ("reldin_codes", "Join the rightmost character of each odd-length string, in input order.", [("['cat','co','a','OWL','']", "'taL'"), ("['ab','cd']", "''"), ("['Z']", "'Z'")], "return ''.join(x[-1] for x in xs if len(x)%2)"),
    ("volfar_gaps", "Remove duplicates and sort the integers in descending order. Return the positive gaps between adjacent values in that ordering.", [("[7,2,6,7,2]", "[1,4]"), ("[-1,-5,0]", "[1,4]"), ("[9,9]", "[]")], "a=sorted(set(xs), reverse=True)\n    return [x-y for x,y in zip(a,a[1:])]"),
    ("sendru_veto", "Count positive inputs whose negative does not occur anywhere in the input. Count repeated positives separately.", [("[2,-2,4,4,0]", "2"), ("[2,2,-2,3,-3]", "0"), ("[7,8,7]", "3")], "a=set(xs)\n    return sum(x>0 and -x not in a for x in xs)"),
    ("keltar_cross", "Return the first index whose inclusive running sum is greater than the sum of the remaining suffix, or -1.", [("[3,-4,5,6]", "3"), ("[2,0,0]", "0"), ("[]", "-1")], "total=sum(xs)\n    prefix=0\n    for i,x in enumerate(xs):\n        prefix+=x\n        if 2*prefix>total: return i\n    return -1"),
    ("drivex_join", "For pairs of strings, keep the pairs where the first string's last character equals the second string's first character. Return their concatenations with that boundary character appearing once. Skip pairs with empty strings.", [("[('son','net'),('a','a'),('bat','ink')]", "['sonet','a']"), ("[('', 'a'),('a','')]", "[]"), ("[('ab','bc')]", "['abc']")], "return [a+b[1:] for a,b in xs if a and b and a[-1]==b[0]]"),
    ("ostrel_foot", "Return the shortest contiguous suffix containing every distinct item that occurs in the input, or an empty list for empty input.", [("[1,2,1,3,2]", "[1,3,2]"), ("[8,8,8]", "[8]"), ("[]", "[]")], "a=set(xs)\n    for i in range(len(xs)-1,-1,-1):\n        a.discard(xs[i])\n        if not a: return list(xs[i:])\n    return []"),
)


def collect(value):
    if isinstance(value, dict):
        if isinstance(value.get("id"), str) or ("key" in value and "instruction_id_list" in value):
            yield value
        for item in value.values():
            yield from collect(item)
    elif isinstance(value, list):
        for item in value:
            yield from collect(item)


def priority(key):
    return hashlib.sha256(f"{SEED}/{key}".encode()).digest()


def freeze(plan):
    if LOCK.exists():
        z = trial.read(LOCK)
        for path, digest in z["pins"].items():
            io.verify(path, digest)
        return z
    old, long = trial.long.freeze()
    base = native.external.freeze()
    inventory = set(exp.REPORT.parent.rglob("protocol.json")) | set(native.REF.REPORT.glob("if_*/protocol.json"))
    excluded_math = list(old["dataset"]["math"]) + list(base["dataset"]["math"]) + long["cases"]
    excluded_if = set()
    for name in inventory:
        for row in collect(trial.read(name)):
            key = row.get("id", "")
            if "question" in row and "/" in key and "gold" in row:
                excluded_math.append(row)
            if isinstance(row.get("key"), int) and "instruction_id_list" in row:
                excluded_if.add(row["key"])
    tok_file = Path(plan["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    past = old | {"dataset": old["dataset"] | {"math": excluded_math}}
    math, source = trial.long.selection.fresh_math(tok, past)
    more, extra = trial.long.selection.fresh_math(
        tok, past | {"dataset": past["dataset"] | {"math": excluded_math + math}}
    )
    math += more[:4]
    code = []
    for key, question, pairs, body in PROGRAMS:
        header = f"def {key}(xs):\n"
        tests = [f"assert {key}({case}) == {output}" for case, output in pairs]
        if check(header + "    " + body, tests) != "pass":
            raise ValueError(f"Independent reference implementation failed: {key}")
        prompt = f"# {question}\n# Example: {tests[0]}\n" + header
        code.append({"id": key, "question": question, "prompt": prompt, "tests": tests,
                     "input_ids": tok.encode(prompt, add_special_tokens=False).ids})
    config = trial.read(io.DIRECT_CONFIG)
    _, split = io.dataset_split(config["dataset"])
    path_if = Path(config["dataset"]["path"])
    rows = {q["key"]: q for q in map(json.loads, path_if.read_text().splitlines())}
    keys = sorted(set(split["holdout"]) - excluded_if, key=lambda x: priority(f"if/{x}"))[:12]
    instructions = []
    for k in keys:
        q = dict(rows[k], id=str(k))
        q["model_prompt"] = "Follow the instruction and give your response.\n\n" + q["prompt"] + "\n"
        q["input_ids"] = tok.encode(q["model_prompt"], add_special_tokens=False).ids
        instructions.append(q)
    panels = {"math": math, "code": code, "ifeval": instructions}
    for name, spec in plan["models"].items():
        native_tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        for queue in panels.values():
            for q in queue:
                if native_tok.encode(q.get("model_prompt", q["prompt"]), add_special_tokens=False).ids != q["input_ids"]:
                    raise ValueError(f"Fresh held input does not match {name} tokenizer")
    paths = inventory | source | extra | {
        Path(__file__), exp.LOCK, tok_file, io.DIRECT_CONFIG, path_if,
    }
    z = {
        "pins": {str(p): io.sha(p) for p in sorted(paths)},
        "cohorts": panels, "role_order": ROLES, "caps": native.CAPS, "stops": plan["stops"], "resample": 10000,
        "seed": SEED, "criterion": (
            "Strict natural EOS and exact math, isolated test execution for code, equal domains. Paired 95% "
            "interval compares candidate with fixed anchor, equal-dose control, and freshly maximized complete "
            "teacher in every draw. Require all three lower ends above 0 and strict IFEval no losses vs anchor."
        ),
    }
    io.write_json(LOCK, z)
    return z


def run(plan, panel, roles, device):
    verdict = trial.read(exp.REPORT / "candidate_author.json")
    if not verdict["qualified"]:
        raise ValueError("The frozen actual author gate prohibits independent generation")
    config = trial.read(io.DIRECT_CONFIG)
    scorer = io.prepare_scorer(config["scorer"], config["dataset"])
    for role in roles:
        filename = exp.WORK / f"independent_{role}.json"
        if filename.exists():
            io.verify(LOCK, trial.read(filename)["protocol_sha256"])
            continue
        if role in ("candidate", "shuffled"):
            receipt = trial.read(exp.REPORT / f"{role}.json")
            io.verify(exp.LOCK, receipt["protocol_sha256"])
            spec = receipt["model"]
        else:
            spec = plan["models"][role]
        model, tok = native.load_model(spec, device)
        values = {}
        with torch.inference_mode():
            for d, rows in panel["cohorts"].items():
                values[d] = native.native(model, tok, plan, rows, d, scorer)
                print(role, d, sum(x["pass"] for x in values[d].values()), len(rows), flush=True)
        io.write_json(filename, {"protocol_sha256": io.sha(LOCK), "model": spec, "rows": values})
        del model
        gc.collect()
        torch.cuda.empty_cache()


def summarize(panel):
    rows, shas = {}, {}
    for role in ROLES:
        filename = exp.WORK / f"independent_{role}.json"
        raw = exp.read_pinned(filename, LOCK)
        shas[role] = io.sha(filename)
        rows[role] = {}
        for d, cohort in panel["cohorts"].items():
            ids = [q["id"] for q in cohort]
            if set(ids) != set(raw[d]):
                raise ValueError("Mismatched paired independent identities")
            rows[role][d] = np.array([raw[d][key]["pass"] for key in ids])
    rng = np.random.default_rng(SEED)
    draws = {
        d: rng.integers(len(q), size=(panel["resample"], len(q))) for d, q in panel["cohorts"].items()
    }
    point = {k: float((q["math"].mean() + q["code"].mean()) * 0.5) for k, q in rows.items()}
    samples = {
        k: (q["math"][draws["math"]].mean(-1) + q["code"][draws["code"]].mean(-1)) * 0.5
        for k, q in rows.items()
    }
    dp = {k: point["candidate"] - point[k] for k in ("fixed_masked", "shuffled")}
    dp["best_teacher"] = point["candidate"] - max(point[k] for k in TEACHERS)
    de = {k: samples["candidate"] - samples[k] for k in ("fixed_masked", "shuffled")}
    de["best_teacher"] = samples["candidate"] - np.maximum.reduce([samples[k] for k in TEACHERS])
    paired = {
        k: {"point_pp": 100 * dp[k], "paired95_pp": (100 * np.quantile(v, [0.025, 0.975])).tolist()}
        for k, v in de.items()
    }
    losses = [
        q["id"]
        for q, a, b in zip(panel["cohorts"]["ifeval"], rows["fixed_masked"]["ifeval"], rows["candidate"]["ifeval"], strict=True)
        if a and not b
    ]
    out = {
        "protocol_sha256": io.sha(LOCK), "raw_sha256": shas,
        "scores": {k: {d: [int(v.sum()), len(v)] for d, v in q.items()} for k, q in rows.items()},
        "point_macro_pp": {k: 100 * v for k, v in point.items()}, "paired": paired, "ifeval_losses": losses,
        "qualified": not losses and all(v["paired95_pp"][0] > 0 for v in paired.values()),
    }
    io.write_json(exp.REPORT / "independent_results.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "summarize"))
    cli.add_argument("--device", default="cuda:4")
    cli.add_argument("--roles", nargs="+", default=ROLES, choices=ROLES)
    args = cli.parse_args()
    locked = exp.freeze()
    held = freeze(locked)
    print("fresh panel frozen", io.sha(LOCK), {k: len(v) for k, v in held["cohorts"].items()}, flush=True)
    if args.action == "run":
        run(locked, held, args.roles, args.device)
    elif args.action == "summarize":
        summarize(held)
