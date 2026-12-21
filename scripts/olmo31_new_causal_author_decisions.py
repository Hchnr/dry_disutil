"""Birth new causal decisions in disjoint authored train-side tasks."""

import argparse
import gc
import itertools
import re
from fractions import Fraction
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import olmo31_action_advantage_gate as actual

io, trial, native = actual.io, actual.trial, actual.native
REPORT = actual.REPORT.parent / "new_causal_author_decisions"
WORK = actual.WORK.parent / "olmo31_new_causal_author_decisions"
LOCK = REPORT / "protocol.json"
ROLES = {"math": "math31", "code": "code31"}


def authors():
    paths = {
        p: 0 for p in itertools.product(range(5), range(4))
    }
    paths[0, 0] = 1
    for a, b in paths:
        if (a, b) in ((1, 1), (3, 2)):
            continue
        if a or b:
            paths[a, b] = paths.get((a - 1, b), 0) + paths.get((a, b - 1), 0)
    outcomes = list(itertools.permutations(range(1, 8), 3))
    favorable = [q for q in outcomes if sum(q) % 4 == 0 and max(q) - min(q) >= 3]
    crt = next(i for i in range(1, 7 * 8 * 9 + 1) if (i % 7, i % 8, i % 9) == (2, 3, 5))
    return (
        ("grid-forbid", "Count paths from (0,0) to (4,3) which at each step add either (1,0) or (0,1), and never visit (1,1) or (3,2).", paths[4, 3]),
        ("distinct-sample", "Sample three distinct integers from 1 through 7 uniformly without replacement. Find the exact probability that their sum is divisible by four and the largest exceeds the smallest by at least three.", Fraction(len(favorable), len(outcomes))),
        ("mod-triple", "Find the least positive integer that has remainder 2 modulo 7, remainder 3 modulo 8 and remainder 5 modulo 9.", crt),
        ("nonrepeat-digits", "How many four-digit positive integers made from digits 0 through 5 have no repeated digit and are divisible by 3?", sum(x[0] != 0 and sum(x) % 3 == 0 for x in itertools.permutations(range(6), 4))),
        ("tilted-affine", "Define x_1=2/5, and x_(n+1)=x_n/3+2/3 for n>=1. Write x_5 as a reduced fraction.", Fraction(1) - Fraction(3, 5 * 81)),
        ("divisor-limit", "How many positive divisors of 12,600 are divisible by 18 but not by 75?", sum(12600 % k == 0 and k % 18 == 0 and k % 75 != 0 for k in range(1, 12601))),
        ("two-urns", "Urn A contains three red and two blue balls. Urn B contains two red and four blue balls. Pick an urn uniformly and draw twice without replacement. Given the observed colors differ, what is the exact probability that urn A was picked?", Fraction(3, 5) / (Fraction(3, 5) + Fraction(8, 15))),
        ("factorial-prime", "What is the exact remainder when 1! + 2! + 3! + ... + 20! is divided by 11?", sum(__import__("math").factorial(x) for x in range(1, 21)) % 11),
    )


CODE = (
    ("prefixmod", "Return the number of contiguous nonempty subarrays with sum divisible by the positive integer divisor. Values may be negative.", "values, divisor", [
        ("[2,1,-3,4],3", "3"), ("[0,0],7", "3"), ("[],3", "0"), ("[-2,1,1],2", "3"),
    ], "return sum(sum(values[i:j])%divisor==0 for i in range(len(values)) for j in range(i+1,len(values)+1))"),
    ("seams", "Given a list of strings, count ordered pairs of distinct indices whose concatenation is a palindrome. Empty strings are allowed.", "items", [
        ("['ab','ba','','aa']", "4"), ("['x','x','y']", "2"), ("[]", "0"),
    ], "return sum((a+b)==(a+b)[::-1] for i,a in enumerate(items) for j,b in enumerate(items) if i!=j)"),
    ("gapset", "Return each index of a value that occurs again later and whose next occurrence is at an even strictly positive distance. Keep output indices in ascending order.", "items", [
        ("[4,1,4,4,1,1,2]", "[0]"), ("[4,3,4,3]", "[0,1]"), ("[]", "[]"),
    ], "out=[]\n    for i,a in enumerate(items):\n        for j in range(i+1,len(items)):\n            if items[j]==a:\n                if (j-i)%2==0: out.append(i)\n                break\n    return out"),
    ("ringcost", "On a circular list of integers, find the minimum sum of the two endpoint values between indices with a specified circular offset. Return zero for an empty list; normalize the offset modulo list length.", "values, offset", [
        ("[6,-2,5,1],2", "-1"), ("[8,4,3],4", "7"), ("[3],12", "6"), ("[],0", "0"),
    ], "return min(x+values[(i+offset)%len(values)] for i,x in enumerate(values)) if values else 0"),
    ("nestedmean", "Group consecutive integers by sign, treating zero as its own category. Return the minimum of the integer sums of these groups, or zero on empty input.", "values", [
        ("[-2,-3,4,1,-1,0,0,-6,-7]", "-13"), ("[3,5,0,4]", "0"), ("[3,5,4]", "12"), ("[]", "0"),
    ], "if not values: return 0\n    out=[]\n    last=None\n    for x in values:\n        sign=(x>0)-(x<0)\n        if sign!=last: out.append(0)\n        out[-1]+=x\n        last=sign\n    return min(out)"),
    ("leastmove", "Find the least number of left rotations of the second list needed to equal the first list. Return -1 when it is impossible; two empty lists need zero rotations.", "first, second", [
        ("[3,1,2],[1,2,3]", "2"), ("[1,1,2],[1,2,1]", "2"), ("[1],[1,1]", "-1"), ("[],[]", "0"),
    ], "if len(first)!=len(second): return -1\n    if not first: return 0\n    for i in range(len(first)):\n        if second[i:]+second[:i]==first: return i\n    return -1"),
    ("bestcorner", "For a rectangular integer matrix, return the greatest sum of the four corners of any adjacent 2-by-2 square, or zero when no such square exists.", "board", [
        ("[[1,2,3],[-4,-5,-6],[7,8,9]]", "6"), ("[[-3,-4],[-2,-10]]", "-19"), ("[[1,2,3]]", "0"), ("[]", "0"),
    ], "if len(board)<2 or len(board[0])<2: return 0\n    return max(board[i][j]+board[i+1][j]+board[i][j+1]+board[i+1][j+1] for i in range(len(board)-1) for j in range(len(board[0])-1))"),
    ("lasttwin", "Return the most recently entered integer that has appeared an odd number of times in the entire input, or None if there is none. Choose by latest last occurrence.", "values", [
        ("[1,2,1,3,2,4,4]", "3"), ("[1,1,2,2]", "None"), ("[]", "None"), ("[4,5,5,6]", "6"),
    ], "return next((x for x in reversed(values) if values.count(x)%2),None)"),
)


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for p, digest in plan["pins"].items():
            io.verify(Path(p), digest)
        return plan
    previous = actual.freeze()
    tokenizer = Path(previous["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    rows = {"math": [], "code": []}
    for k, text, gold in authors():
        prompt = ("Solve the following math problem step by step. The last line of your response should be the "
                  "answer to the problem in form Answer: $Answer (without quotes) where $Answer is the answer "
                  f"to the problem.\n\n{text}\n\nRemember to put your answer on its own line after \"Answer:\"\n")
        rows["math"].append({"id": "fresh-author-math-" + k, "question": text, "prompt": prompt, "gold": str(gold)})
    for key, question, args, trials, reference in CODE:
        function = "frozen_author_" + key
        decl = f"def {function}({args}):\n"
        tests = [f"assert {function}({x}) == {y}" for x, y in trials]
        if check(decl + "    " + reference, tests) != "pass":
            raise ValueError(f"Independent fresh author benign reference is inconsistent: {key}")
        rows["code"].append({"id": "fresh-author-code-" + key, "question": question, "prompt": f"# {question}\n\n" + decl, "tests": tests})
    for d, cases in rows.items():
        role = ROLES[d]
        role_tok = Tokenizer.from_file(str(Path(previous["models"][role]["path"]) / "tokenizer.json"))
        for q in cases:
            q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
            if role_tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]:
                raise ValueError("Fresh author teacher tokenizer incompatible")
    paths = (
        Path(__file__), Path(actual.__file__), actual.LOCK, Path(previous["physical_receiver"]), tokenizer,
        Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/_isolated_python.py"),
    )
    plan = {
        "pins": {str(p): io.sha(p) for p in paths}, "cases": rows, "roles": ROLES, "stops": previous["stops"],
        "author_training_only": True,
        "protection": (
            "Genuinely separate new author-authored mathematical problems and benign isolated programs, "
            "none is a rewrite of the seven old families. All compared from original raw author prompt "
            "with own actual native EOS. Pick one first shared-history divergence only when full teacher "
            "is actually successful and no-op is not, old verified literal pairs explicitly excluded. "
            "At most one alternate force; natural after; compare no-op and a separate deficit-matched native choice if feasible."
        ),
        "stop_phase": (
            "For a true unfinished failure, prospectively search for an explicit correct answer or an actual "
            "executable prefix of the receiver's own continuation. At the first independently correct "
            "candidate boundary inspect native EOS. If top4 and within 4 logits use exactly EOS at that "
            "position; same-cache original control remains free. This is stop sufficiency only, never "
            "a full-completion capability transfer. Add no writer or runtime before causal outcomes."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def stop_candidate(d, q, baseline, tok):
    if baseline["finish"] != "length" or baseline["pass"]:
        return None
    ids = baseline["tokens"]
    if d == "math":
        for j in range(max(64, len(ids) - 512), len(ids)):
            if not re.search(r"[}\n\d]", tok.decode(ids[j-1:j], skip_special_tokens=False)):
                continue
            text = tok.decode(ids[:j], skip_special_tokens=False)
            tail = text[-128:]
            if re.search(r"(answer|boxed|result is)", tail, flags=re.I) and native.external.correct(d, q, text)[0]:
                return j
        return None
    boundaries = [
        j for j in range(12, len(ids)) if "\n" in tok.decode(ids[j-1:j], skip_special_tokens=False)
    ]
    shortlist = boundaries if len(boundaries) <= 12 else [boundaries[len(boundaries) * i // 12] for i in range(12)]
    return next((j for j in shortlist if native.external.correct(d, q, tok.decode(ids[:j], skip_special_tokens=False))[0]), None)


def run(plan, device):
    early = actual.freeze()
    receiver, tok = actual.carrier.load_artifact(trial.read(Path(early["physical_receiver"])), device, mode="pruned")
    base, source = {}, {}
    for d, rows in plan["cases"].items():
        base[d], _, _ = actual.trace(receiver, tok, plan, d, rows)
        print("new author resident anchor", d, sum(r["pass"] for r in base[d].values()), len(rows), flush=True)
    for d, rows in plan["cases"].items():
        role = ROLES[d]
        teacher, teacher_tok = native.load_model(early["models"][role], device)
        source[d], _, _ = actual.trace(teacher, teacher_tok, plan, d, rows)
        print("new author full teacher", role, sum(r["pass"] and r["finish"] == "eos" for r in source[d].values()), len(rows), flush=True)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
    results, raw = {}, {"receiver": base, "teachers": source, "forced": {}}
    old_pairs = {
        (e["winner"], e["alternative"]) for e in trial.read(actual.REPORT / "discovery.json")["events"].values()
        if e.get("verified")
    }
    for d, queue in plan["cases"].items():
        first, terminal = {}, {}
        for q in queue:
            k = q["id"]
            a, t = base[d][k], source[d][k]
            if a["pass"]:
                continue
            j = next((i for i, (u, v) in enumerate(zip(a["tokens"], t["tokens"])) if u != v), None)
            if t["pass"] and t["finish"] == "eos" and j is not None and j <= 256:
                pair = (a["tokens"][j], t["tokens"][j])
                if pair not in old_pairs and pair[1] < min(plan["stops"]):
                    first[k] = {"index": j, "winner": pair[0], "alternative": pair[1]}
            j = stop_candidate(d, q, a, tok)
            if j is not None:
                terminal[k] = {"index": j, "winner": a["tokens"][j]}
        raw["forced"][d], results[d] = {}, {}
        for name, desired in (("new_teacher_fork", first), ("new_end_decision", terminal)):
            if not desired:
                results[d][name] = {"positions": 0, "reachable": 0, "true_gains": [], "cases": {}}
                continue
            control, logits, _ = actual.trace(receiver, tok, plan, d, queue, desired)
            if any(not actual.same(q, base[d][k]) for k, q in control.items()):
                raise ValueError("New author candidate operating point not exactly reproducible")
            allowed, rejected, matched = {}, {}, {}
            for k, want in desired.items():
                z, _ = logits[k]
                w = want["winner"]
                if int(z.argmax()) != w:
                    raise ValueError("New source native argmax differs")
                t = want.get("alternative", max(plan["stops"], key=lambda i: float(z[i])))
                ids = z.topk(4).indices.tolist()
                gap = float(z[w].float() - z[t].float())
                if t not in ids or gap > 4:
                    rejected[k] = {"gap": gap, "native_top4": ids, "alternative": t, **want}
                    continue
                allowed[k] = want | {"alternative": t, "gap": gap, "native_top4": ids}
                rivals = [i for i in ids if i not in (*plan["stops"], w, t) and float(z[w].float() - z[i].float()) <= 4]
                if rivals:
                    other = min(rivals, key=lambda i: abs(float(z[w].float() - z[i].float()) - gap))
                    matched[k] = want | {"alternative": other, "gap": float(z[w].float() - z[other].float())}
            outcome = {}
            raw["forced"][d][name] = {}
            for arm, ops in (("tested", allowed), ("matched", matched)):
                if not ops:
                    continue
                after, _, _ = actual.trace(receiver, tok, plan, d, queue, ops, force=True)
                if any(not actual.same(r, base[d][k]) for k, r in after.items() if k not in ops):
                    raise ValueError("New forced decision affected native sibling")
                raw["forced"][d][name][arm] = after
                for k, operation in ops.items():
                    z = after[k]
                    prior = base[d][k]["tokens"][:operation["index"]]
                    unless_stop = operation["alternative"] not in plan["stops"]
                    expected = prior + ([operation["alternative"]] if unless_stop else [])
                    if z["tokens"][:len(expected)] != expected or (not unless_stop and z["finish"] != "eos"):
                        raise ValueError("Live new author override not observed exactly")
                    outcome.setdefault(k, {})[arm] = operation | {
                        "strict": z["pass"] and z["finish"] == "eos", "length": len(z["tokens"]), "finish": z["finish"],
                        "genuinely_new_nonterminal_action": unless_stop,
                    }
            positives = [k for k, q in outcome.items() if q.get("tested", {}).get("strict")]
            results[d][name] = {
                "positions": len(desired), "reachable": len(allowed), "true_gains": positives,
                "matched_controls": len(matched), "cases": outcome, "rejected": rejected,
            }
            print("new author causal intervention", d, name, len(desired), len(allowed), positives, flush=True)
    raw_path = WORK / "source_raw.json"
    io.write_json(raw_path, {"protocol_sha256": io.sha(LOCK), **raw})
    io.write_json(REPORT / "results.json", {
        "protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw_path),
        "outcomes": results,
        "actual_full_teacher_pass_eos": {d: sum(x["pass"] and x["finish"] == "eos" for x in q.values()) for d, q in source.items()},
        "actual_receiver_pass_eos": {d: sum(x["pass"] and x["finish"] == "eos" for x in q.values()) for d, q in base.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:7")
    args = parser.parse_args()
    plan = freeze()
    print("fresh causal authors frozen", io.sha(LOCK), {d: len(v) for d, v in plan["cases"].items()}, flush=True)
    if args.action == "run":
        run(plan, args.device)
