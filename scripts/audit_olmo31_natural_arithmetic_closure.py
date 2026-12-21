"""Physically matched free decode after a single non-answer, non-EOS action."""

import argparse
import re
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_numeric_counterfactual_transfer as numeric
from scripts import olmo31_natural_arithmetic_closure_cases as author
from scripts.ifeval_run import sha, verify, write_json

handoff = numeric.handoff
READ = handoff.archive.old.READ
PRIVATE = handoff.probe.safety.reserved.write_private
REPORT = handoff.REPORT.with_name("natural_arithmetic_closure")
WORK = handoff.WORK.with_name("natural_arithmetic_closure")
LOCK, CASES, MATCH = REPORT / "protocol.json", WORK / "cases.json", REPORT / "cohorts.json"
ADMITTED = WORK / "admitted.json"
GROUP, ROLES = numeric.GROUP, numeric.ROLES
ARMS = ("self", "affirmative", "hesitation", "blank")
OP = r"//|\\times|\\cdot|\\div|[×÷*+/−–-]"
NUM = r"-?\d{1,6}"
EQUALITY = re.compile(
    rf"(?<![\d.])(?P<a>{NUM})\s*(?P<op1>{OP})\s*(?P<b>{NUM})"
    rf"(?:\s*(?P<op2>{OP})\s*(?P<c>{NUM}))?\s*=\s*(?P<answer>{NUM})(?!\d|\.\d)"
)
OPCODE = {"\\times": "*", "\\cdot": "*", "×": "*", "÷": "/", "\\div": "/",
          "//": "floor/", "−": "-", "–": "-"}


def token_table(toks):
    def agreed(surface):
        ids = [t.encode(surface, add_special_tokens=False).ids for t in toks.values()]
        if len(ids[0]) == 1 and all(v == ids[0] for v in ids) and all(
                t.decode(ids[0], skip_special_tokens=False) == surface for t in toks.values()):
            return ids[0][0]
        return None

    blank = agreed("\n")
    if blank is None:
        raise ValueError("No single blank-format action under the two tokenizers")
    rows = {}
    for blank_prefix in ("", " "):
        for word in ("Wait", "But", "However", "Hmm", "wait", "but", "however", "hmm"):
            if word[0].isupper():
                proposed, foil = "Therefore", "However" if word != "However" else "But"
            else:
                proposed, foil = "therefore", "however" if word != "however" else "but"
            words = (word, proposed, foil)
            ids = [agreed(blank_prefix + surface) for surface in words]
            if all(n is not None for n in ids) and len(set(ids + [blank])) == 4:
                rows[str(ids[0])] = dict(zip(ARMS, (*ids, blank), strict=True)) | {"surfaces": words}
    if len(rows) < 8:
        raise ValueError("Incomplete prevalidated lexical token table")
    return rows


def freeze():
    if LOCK.exists():
        P = READ(LOCK)
        verify(CASES, P["cases_sha256"])
        for f, digest in P["pins"].items():
            verify(f, digest)
        return P
    prior = handoff.freeze()
    tok = {r: Tokenizer.from_file(str(Path(prior["models"][r]["path"]) / "tokenizer.json")) for r in ROLES}
    old_rows = [q for rows in READ(handoff.archive.old.CASES).values() for q in rows]
    old_rows += READ(handoff.CASES) + READ(numeric.CASES)
    known = {tuple(q["input_ids"]) for q in old_rows}
    inventories = {}
    for split in ("dev", "confirm"):
        rows = author.rows(split)
        for q in rows:
            text = q["question"]
            if handoff.probe.safety.outside_scope(text):
                raise ValueError(f"Outside harmless integer arithmetic {q['id']}")
            q["prompt"] = ("Solve the following math problem step by step. Give the exact final value on "
                           f"a separate line headed Answer:.\n\n{text}\n")
            q["input_ids"] = ids = tok["math31"].encode(q["prompt"], add_special_tokens=False).ids
            if ids != tok["code"].encode(q["prompt"], add_special_tokens=False).ids or tuple(ids) in known:
                raise ValueError(f"Historical duplication or tokenizer mismatch {q['id']}")
            known.add(tuple(ids))
        inventories[split] = sorted(rows, key=lambda q: handoff.order("closure-v1/" + q["id"]))
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    PRIVATE(CASES, inventories)
    files = (Path(__file__), Path(author.__file__), Path(numeric.__file__), Path(handoff.__file__), handoff.LOCK,
             handoff.CASES, numeric.CASES, handoff.archive.old.CASES,
             Path("src/drydistill/olmo_prefix_splice.py"), Path("src/drydistill/olmo_fixed_shape_decode.py"),
             Path("src/drydistill/olmo_decode.py"))
    tables = token_table(tok)
    if any({v[arm] for arm in ARMS} & set(prior["stops"]) for v in tables.values()):
        raise ValueError("One lexical action is a stop token")
    P = {k: prior[k] for k in ("models", "parameters", "stops", "batch", "archive_limits")}
    P.update(cases_sha256=sha(CASES), pins={str(f): sha(f) for f in files}, tables=tables,
             inventory={s:len(rows) for s,rows in inventories.items()},
             scope="30 new ordinary arithmetic development items and 24 sealed differently numbered confirmation "
                   "items. None of the confirmation is used here for action selection. No old outcomes are used "
                   "for intervention selection. Original native prompt and complete response are fixed per row.",
             admission="Native output length-capped, not strict; no explicit answer before intervention. "
                       "Within 24 suffix tokens of an exact trusted equality, replace the earliest first "
                       "eligible hesitation token after the equality. Only choose from an equal one-token table. "
                       "The original action, affirmative connective, alternate hesitation connective and a "
                       "single newline are compared, with no forced number or EOS.",
             physical_gate="Three distinct development items across at least two families on one intact recipient, "
                           "with exact self replay and affirmative strict success while both hesitation and blank fail. "
                           "Score final exact answer, natural EOS, and the joint strict endpoint separately.")
    write_json(LOCK, P)
    print(P["inventory"], "lexical token rows", len(tables), "sha", sha(LOCK), flush=True)
    return P


def packet(role, arm, p, data=None):
    path = WORK / f"{role}_{arm}.json"
    name = REPORT / f"{role}_{arm}.json"
    if data is not None:
        PRIVATE(path, data)
        receipt = {"lock": sha(LOCK), "model": p["models"][role], "path": str(path), "sha256": sha(path)}
        if arm.startswith("action"):
            receipt["cohort"] = sha(MATCH)
        write_json(name, receipt)
        return data
    r = READ(name)
    verify(LOCK, r["lock"])
    verify(r["path"], r["sha256"])
    if "cohort" in r:
        verify(MATCH, r["cohort"])
    if r["model"] != p["models"][role]:
        raise ValueError("Checkpoint identity changed")
    return READ(r["path"])


def run_native(role, device):
    p = freeze()
    data = READ(CASES)["dev"]
    net, tok = handoff.open_model(role, device, p)
    handoff.check_tokenizer(tok, data)
    results = {}
    for k in range(0, len(data), p["batch"]):
        label = f"natural_{k:02d}"
        if (REPORT / f"{role}_{label}.json").exists():
            delta = packet(role, label, p)
        else:
            delta = handoff.generation(net, tok, GROUP, data[k:k+p["batch"]], p)
            packet(role, label, p, delta)
        results.update(delta)
    packet(role, "natural", p, results)


def accepted(match, q):
    if int(match["answer"]) != int(q["answer"]):
        return False
    values = tuple(int(match[t]) for t in ("a", "b", "c") if match[t] is not None)
    operators = [match[t] for t in ("op1", "op2") if match[t] is not None]
    ops = [OPCODE.get(op, op) for op in operators]
    return any(len(ops) == len(terms) - 1 and all(kind == op for op in ops)
               and (tuple(terms) == values or (kind in {"*", "+"} and sorted(terms) == sorted(values)))
               for terms, kind in q["equalities"])


def last_equality(text, q):
    return next((m for m in reversed(list(EQUALITY.finditer(text.replace("$", " ")))) if accepted(m, q)), None)


def histories(case, native, tok, tables):
    if native["finish"] != "length" or native["strict"]:
        return None, "native_not_capped"
    tokens = native["tokens"]
    text = tok.decode(tokens, skip_special_tokens=False)
    if last_equality(text, case) is None:
        return None, "no_trusted_equality"
    for i, word in enumerate(tokens[:1536]):
        actions = tables.get(str(word))
        if actions is None:
            continue
        text = tok.decode(tokens[:i], skip_special_tokens=False)
        equality = last_equality(text, case)
        if equality is None or len(tok.encode(text[equality.end():], add_special_tokens=False).ids) > 24:
            continue
        if handoff.grade(case, GROUP, text, "length")["explicit_answer"] is not None:
            continue
        return {"case": case, "prefix": tokens[:i], "native_next": word, "actions": actions,
                "certified_equality": equality.group(0), "natural": native}, "admitted"
    return None, "no_matching_hesitation"


def admit():
    p = freeze()
    if MATCH.exists():
        saved = READ(MATCH)
        verify(LOCK, saved["lock"])
        verify(ADMITTED, saved["sha256"])
        for f, h in saved["origins"].items():
            verify(f, h)
        return READ(ADMITTED)
    cases = READ(CASES)["dev"]
    result, statuses = {}, {}
    sources = {}
    for role in ROLES:
        root = Path(p["models"][role]["path"])
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        native = packet(role, "natural", p)
        source = REPORT / f"{role}_natural.json"
        sources[str(source)] = sha(source)
        result[role], statuses[role] = [], {}
        for q in cases:
            event, status = histories(q, native[q["id"]], tok, p["tables"])
            statuses[role][q["id"]] = status
            if event is not None:
                result[role].append(event)
    PRIVATE(ADMITTED, result)
    n = {r: len(v) for r,v in result.items()}
    write_json(MATCH, {"lock": sha(LOCK), "sha256": sha(ADMITTED), "origins": sources,
                       "n": n, "case_status": statuses})
    print("admission", n, flush=True)
    return result


def interventions(role, device):
    p = freeze()
    cohort = {q["case"]["id"]: q for q in admit()[role]}
    if not cohort:
        packet(role, "action_all", p, {})
        return
    data = READ(CASES)["dev"]
    net, tok = handoff.open_model(role, device, p)
    done = {}
    for arm in ARMS:
        done[arm] = {}
        for k in range(0, len(data), p["batch"]):
            block = data[k:k+p["batch"]]
            rows = {q["id"]: cohort[q["id"]] for q in block if q["id"] in cohort}
            if not rows:
                continue
            label = f"action_{arm}_{k:02d}"
            if (REPORT / f"{role}_{label}.json").exists():
                outcomes = packet(role, label, p)
            else:
                specs = {q["id"]:Splice() for q in block}
                for ident, row in rows.items():
                    specs[ident] = Splice(tuple(row["prefix"]), row["native_next"], (row["actions"][arm],))
                raw = handoff.generation(net, tok, GROUP, block, p, specs)
                outcomes = {ident: raw[ident] for ident in rows}
                packet(role, label, p, outcomes)
            for ident, o in outcomes.items():
                row = rows[ident]
                pivot = len(row["prefix"])
                if (o["applied"] != [row["actions"][arm]] or o["tokens"][:pivot] != row["prefix"]
                        or o["tokens"][pivot] != row["actions"][arm]):
                    raise ValueError(f"Native same-history token did not reproduce {role}/{ident}/{arm}")
            done[arm].update(outcomes)
    packet(role, "action_all", p, done)


def report():
    p = freeze()
    data = READ(CASES)["dev"]
    cohort = admit()
    summary = {}
    for role in ROLES:
        base = packet(role, "natural", p)
        nat = {field:sum(q[field] for q in base.values()) for field in ("raw_correct", "correct", "strict")}
        nat["n"] = len(data)
        nat["eos"] = sum(q["finish"] == "eos" for q in base.values())
        outcomes = packet(role, "action_all", p)
        details = []
        for row in cohort[role]:
            ident = row["case"]["id"]
            record = {a:{key:outcomes[a][ident][key] for key in ("strict", "correct", "raw_correct", "finish",
                                                                "native_margins")}
                      for a in ARMS}
            same = all(outcomes["self"][ident][key] == row["natural"][key]
                       for key in ("tokens", "finish", "strict", "correct", "raw_correct"))
            details.append({"id": ident, "family": row["case"]["family"], "pivot": len(row["prefix"]),
                            "same_self": same, "outcomes": record, "equation": row["certified_equality"]})
        qual = [q for q in details if q["same_self"] and q["outcomes"]["affirmative"]["strict"]
                and not any(q["outcomes"][a]["strict"] for a in ("self", "hesitation", "blank"))]
        summary[role] = {"natural": nat, "admitted": len(details), "rows": details,
                         "strict_increment_over_all": [q["id"] for q in qual],
                         "physical_gate": len(qual) >= 3 and len({q["family"] for q in qual}) >= 2}
    output = {"lock": sha(LOCK), "cohorts": sha(MATCH), "summary": summary}
    write_json(REPORT / "result.json", output)
    print(output, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "native", "admit", "intervene", "report"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "native":
        run_native(args.role, args.device)
    elif args.action == "admit":
        admit()
    elif args.action == "intervene":
        interventions(args.role, args.device)
    else:
        report()
