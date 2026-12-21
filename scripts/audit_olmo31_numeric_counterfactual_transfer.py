"""Exact Code3.1 arithmetic complement on new numeric siblings of ordinary relations."""

import argparse
from fractions import Fraction
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_reciprocal_handoff as handoff
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = handoff.probe, handoff.BASE
REPORT = handoff.REPORT.with_name("numeric_counterfactual_transfer")
WORK = handoff.WORK.with_name("numeric_counterfactual_transfer")
LOCK, CASES, MATCH = REPORT / "protocol.json", WORK / "cases.json", REPORT / "cohorts.json"
PRIVATE = WORK / "admitted.json"
GROUP, HORIZON = "math_canonical", 48
ROLES = ("math31", "code")


def rows():
    cases = []
    for family in ("total_weight", "remaining_distance", "simultaneous_rate",
                   "space_capacity", "relative_rank", "nested_quantity"):
        for context in range(2):
            for variant in range(2):
                a, b, c = ((29, 14, 6), (23, 17, 4))[context]
                v = variant
                color = ("copper", "cedar")[context]
                if family == "total_weight":
                    large = 6 * a
                    small = Fraction(2, 3) * large
                    n = 2 + v + context
                    q = (f"A {color} display uses one large model weighing {large} grams and {n} identical smaller "
                         "models. A smaller model weighs two thirds as much as the large one. What is their combined weight in grams?")
                    gold = large + n * small
                elif family == "remaining_distance":
                    distance = 21 * a
                    amount = (2 + v) * b
                    days = 3 + context
                    q = (f"A cycling route covers {distance} kilometers. The rider cycles {amount} kilometers "
                         f"per day on each of the first {days} days. How many kilometers are still left on the route?")
                    gold = distance - amount * days
                elif family == "simultaneous_rate":
                    first, second = 4 * a, 6 * b
                    hours = 3 + v + context
                    q = (f"One pottery line makes {first} cups every 4 hours. A separate line makes {second} cups every "
                         f"6 hours. Both lines work at constant rates. How many cups do the two lines make altogether in {hours} hours?")
                    gold = (a + b) * hours
                elif family == "space_capacity":
                    big = 8 * a
                    rooms = 2 + v + context
                    q = (f"A workshop building has one hall with {big} seats. A nearby building has {rooms} small rooms, "
                         "each with one eighth as many seats as the hall. How many seats are there in both buildings in total?")
                    gold = big + rooms * a
                elif family == "relative_rank":
                    start, lost, passed = 2 + context, c + 3, c - 2
                    final_pass = 1 + v
                    q = (f"A runner begins in position {start}. First {lost} runners overtake her. Later she passes "
                         f"{passed} runners, then {c} runners overtake her. Just before the finish she passes "
                         f"{final_pass} more runners. What is her finishing position?")
                    gold = start + lost - passed + c - final_pass
                else:
                    stock = 15 * (2 + context)
                    factor = 2 + v
                    q = (f"A bin can hold {stock} large wooden pieces. It can hold {factor} times as many medium "
                         "pieces as large pieces. Three small pieces take the same space as a medium piece. "
                         "How many small pieces can it hold?")
                    gold = stock * factor * 3
                cid = f"math-transfer/{family}/{context}/{variant}"
                cases.append({"id": cid, "family": family, "pair": f"{family}/{context}",
                              "peer": f"math-transfer/{family}/{context}/{1-variant}", "question": q,
                              "answer": str(gold), "gold": str(gold),
                              "prompt": ("Solve the following math problem step by step. Give the exact final "
                                         f"value on a separate line headed Answer:.\n\n{q}\n")})
    return sorted(cases, key=lambda q: handoff.order(f"numeric-v1/{q['id']}"))


def freeze():
    if LOCK.exists():
        p = handoff.archive.old.READ(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(CASES, p["case_sha256"])
        return p
    old = handoff.freeze()
    models = old["models"]
    tok = Tokenizer.from_file(str(Path(models["math31"]["path"]) / "tokenizer.json"))
    data = rows()
    lookup = {q["id"]: q for q in data}
    old_rows = handoff.archive.old.READ(handoff.archive.old.CASES)
    historical = {tuple(q["input_ids"]) for group in old_rows.values() for q in group}
    historical |= {tuple(q["input_ids"]) for q in handoff.archive.old.READ(handoff.CASES)}
    for q in data:
        q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
        if (probe.safety.outside_scope(q["question"]) or tuple(q["input_ids"]) in historical
                or q["gold"] == lookup[q["peer"]]["gold"]):
            raise ValueError("One numeric sibling is out of scope, unchanged, or archival")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, data)
    q = {k: old[k] for k in ("models", "parameters", "stops", "batch", "archive_limits")}
    q.update(pins={str(f): sha(f) for f in (Path(__file__), Path(handoff.__file__), handoff.LOCK, handoff.CASES,
                                             handoff.archive.old.LOCK, handoff.archive.old.CASES)},
             case_sha256=sha(CASES), n=len(data), late_history=HORIZON,
             scope="Six elementary relation types inspired by already exposed naturally Code-only GSM8K cases. "
                   "Each new pair fixes the story and changes one input count. None of the official 96 prompts "
                   "or recent independent panels enter the invented cases. Match the old canonical arithmetic "
                   "template and physical native shapes. Preserve original packet and slot in each crossover. "
                   "Numerical correctness is tracked separately from strict EOS.",
             admission="Retain new Code3.1 strict successes where Math3.1 does not even have the right raw number. "
                       "Require both original prefix lengths beyond 48 and the two equal-length prefixes "
                       "different and neither already correct. Reconstruct actual 48-token histories without "
                       "re-encoding. A physically viable complement needs at least three cases in two independent "
                       "families, in which the actual Code model still passes on Math's failing history and "
                       "Code also passes the paired numeric sibling naturally.")
    write_json(LOCK, q)
    return q


def write(role, arm, q, payload):
    path = WORK / f"{role}_{arm}.json"
    probe.safety.reserved.write_private(path, payload)
    receipt = {"protocol_sha256": sha(LOCK), "model": q["models"][role],
               "path": str(path), "sha256": sha(path)}
    if arm.startswith("prefix_") or arm == "handoff":
        receipt["cohorts_sha256"] = sha(MATCH)
    write_json(REPORT / f"{role}_{arm}.json", receipt)


def read(role, arm, q):
    doc = handoff.archive.old.READ(REPORT / f"{role}_{arm}.json")
    verify(LOCK, doc["protocol_sha256"])
    verify(doc["path"], doc["sha256"])
    if "cohorts_sha256" in doc:
        verify(MATCH, doc["cohorts_sha256"])
    if doc["model"] != q["models"][role]:
        raise ValueError("Wrong intact endpoint")
    return handoff.archive.old.READ(doc["path"])


def native(role, device):
    p = freeze()
    model, tok = handoff.open_model(role, device, p)
    data = handoff.archive.old.READ(CASES)
    handoff.check_tokenizer(tok, data)
    combined = {}
    for k in range(0, len(data), p["batch"]):
        arm = f"piece_{k}"
        if (REPORT / f"{role}_{arm}.json").exists():
            batch = read(role, arm, p)
        else:
            batch = handoff.generation(model, tok, GROUP, data[k:k+p["batch"]], p)
            write(role, arm, p, batch)
        combined.update(batch)
    write(role, "natural", p, combined)
    print(role, len(combined), "strict", sum(v["strict"] for v in combined.values()),
          "raw", sum(v["raw_correct"] for v in combined.values()), flush=True)


def match():
    p = freeze()
    if MATCH.exists():
        doc = handoff.archive.old.READ(MATCH)
        verify(LOCK, doc["protocol_sha256"])
        verify(PRIVATE, doc["sha256"])
        for f, digest in doc["origins"].items():
            verify(f, digest)
        return handoff.archive.old.READ(PRIVATE)
    both = {r: read(r, "natural", p) for r in ROLES}
    tok = Tokenizer.from_file(str(Path(p["models"]["math31"]["path"]) / "tokenizer.json"))
    cases = []
    inventory = {"code_only_strict": 0, "code_only_numeric": 0, "eligible": 0, "peer_teacher_correct": 0}
    for q in handoff.archive.old.READ(CASES):
        i = q["id"]
        native = {r: m[i] for r,m in both.items()}
        a,b = native["math31"],native["code"]
        if b["strict"] and not a["strict"]:
            inventory["code_only_strict"] += 1
        if not b["strict"] or a["raw_correct"]:
            continue
        inventory["code_only_numeric"] += 1
        prefix = {r: v["tokens"][:HORIZON] for r,v in native.items()}
        if any(len(v["tokens"]) <= HORIZON for v in native.values()) or prefix["math31"] == prefix["code"]:
            continue
        if any(handoff.grade(q, GROUP, tok.decode(v, skip_special_tokens=False), "length")["correct"] for v in prefix.values()):
            continue
        sibling = both["code"][q["peer"]]["strict"]
        cases.append({"case": q, "prefix": prefix, "natural": native, "peer_teacher_correct": sibling})
        inventory["eligible"] += 1
        inventory["peer_teacher_correct"] += int(sibling)
    probe.safety.reserved.write_private(PRIVATE, cases)
    origins = [REPORT / f"{r}_natural.json" for r in ROLES]
    write_json(MATCH, {"protocol_sha256": sha(LOCK), "sha256": sha(PRIVATE), "inventory": inventory,
                       "origins": {str(f): sha(f) for f in origins}})
    print(inventory, flush=True)
    return cases


def cross(role, device):
    p = freeze()
    cohort = match()
    if not cohort:
        write(role, "handoff", p, {})
        return
    model, tok = handoff.open_model(role, device, p)
    data = handoff.archive.old.READ(CASES)
    handoff.check_tokenizer(tok, data)
    selected = {q["case"]["id"]: q for q in cohort}
    observed = {}
    for donor in ROLES:
        arm = f"prefix_{donor}"
        if (REPORT / f"{role}_{arm}.json").exists():
            observed[donor] = read(role, arm, p)
            continue
        found = {}
        for k in range(0, len(data), p["batch"]):
            block = data[k:k+p["batch"]]
            target = {q["id"]: selected[q["id"]] for q in block if q["id"] in selected}
            if not target:
                continue
            packet = f"{arm}_piece_{k}"
            if (REPORT / f"{role}_{packet}.json").exists():
                found.update(read(role, packet, p))
                continue
            splices = {q["id"]: Splice() for q in block}
            for key, q in target.items():
                splices[key] = Splice((), q["natural"][role]["tokens"][0], tuple(q["prefix"][donor]))
            scored = handoff.generation(model, tok, GROUP, block, p, splices)
            evidence = {key: scored[key] for key in target}
            write(role, packet, p, evidence)
            found.update(evidence)
        if any(found[key]["applied"] != q["prefix"][donor]
               or found[key]["tokens"][:HORIZON] != q["prefix"][donor] for key, q in selected.items()):
            raise ValueError("Exact paired history forcing changed")
        observed[donor] = found
        write(role, arm, p, found)
    write(role, "handoff", p, observed)


def report():
    p = freeze()
    cohort = match()
    natural = {r: read(r, "natural", p) for r in ROLES}
    cross_outputs = {r: read(r,"handoff",p) for r in ROLES}
    cases = handoff.archive.old.READ(CASES)
    pairs = {}
    for case in cases:
        pairs.setdefault(case["pair"], []).append(case["id"])
    aggregates = {r: {"strict": sum(q["strict"] for q in v.values()), "raw": sum(q["raw_correct"] for q in v.values()),
                      "eos": sum(q["finish"] == "eos" for q in v.values()),
                      "strict_pairs": sum(all(v[i]["strict"] for i in pair) for pair in pairs.values()),
                      "raw_pairs": sum(all(v[i]["raw_correct"] for i in pair) for pair in pairs.values())}
                  for r,v in natural.items()}
    families = {f: {r: {"strict": sum(v[q["id"]]["strict"] for q in cases if q["family"] == f),
                        "raw": sum(v[q["id"]]["raw_correct"] for q in cases if q["family"] == f)}
                    for r, v in natural.items()}
                for f in sorted({q["family"] for q in cases})}
    results = []
    for row in cohort:
        i = row["case"]["id"]
        exact = all(all(cross_outputs[r][r][i][label] == natural[r][i][label]
                        for label in ("tokens","finish","correct","strict","raw_correct")) for r in ROLES)
        results.append({"id": i, "family": row["case"]["family"], "both_exact": exact,
                        "peer_teacher_correct": row["peer_teacher_correct"],
                        "code_on_math": cross_outputs["code"]["math31"][i]["strict"],
                        "math_on_code": cross_outputs["math31"]["code"][i]["strict"]})
    target = [x for x in results if x["both_exact"] and x["peer_teacher_correct"] and x["code_on_math"]]
    passed = len(target) >= 3 and len({r["family"] for r in target}) >= 2
    d = {"protocol_sha256": sha(LOCK), "cohort_sha256": sha(MATCH), "natural": aggregates,
         "natural_by_family": families, "rows": results,
         "within_history_supported": target, "construction_gate": passed}
    write_json(REPORT / "result.json", d)
    print(d, flush=True)


if __name__ == "__main__":
    e = argparse.ArgumentParser(description=__doc__)
    e.add_argument("action", choices=("freeze","native","match","cross","report"))
    e.add_argument("--role", choices=ROLES)
    e.add_argument("--device", default="cuda:0")
    args = e.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "native":
        native(args.role,args.device)
    elif args.action == "match":
        match()
    elif args.action == "cross":
        cross(args.role,args.device)
    else:
        report()
