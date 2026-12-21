"""Track the first native scoped arithmetic operation and replay it on a paired target."""

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_arithmetic_final_quantity_policy as recent
from scripts import eval_olmo31_arithmetic_final_quantity_canonical as canon
from scripts import eval_olmo31_clause_math_row_transplant as transplant
from scripts import olmo31_arithmetic_operation_fork_cases as author
from scripts.ifeval_run import sha, verify, write_json

handoff = recent.handoff
READ, PRIVATE = recent.READ, recent.PRIVATE
REPORT = recent.REPORT.with_name("arithmetic_operation_fork")
WORK = recent.WORK.with_name("arithmetic_operation_fork")
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"
STUDENT, DONOR = "math_forward", "code"
ROLES = (STUDENT, DONOR)
GROUP = recent.GROUP
SPLITS = ("dev", "confirm")
OPS = {"+": "+", "-": "-", "−": "-", "–": "-", "*": "*", "×": "*", r"\times": "*", r"\cdot": "*",
       "/": "/", "÷": "/", r"\div": "/"}
NUM = r"(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d{1,6})(?!\d|\.\d)"
REL = re.compile(rf"(?P<a>{NUM})\s*(?P<op>\\times|\\cdot|\\div|[+−–×÷*/-])\s*"
                 rf"(?P<b>{NUM})(?:\s*=\s*(?P<c>{NUM}))?")
MARK = re.compile(r"(?im)(?:^[ \t]*(?:\*\*)?(?:the\s+)?(?:final\s+)?answer(?:\s+is|[ \t]*:)[ \t]*(?:\*\*)?|"
                  r"(?:^|\n)[ \t]*\\boxed[ \t]*\{[ \t]*)"
                  r"(?:\\\(|\\boxed[ \t]*\{|\$)?[ \t]*(?P<value>\d{1,6})(?!\d|\.\d)")
MAX_PIVOT = 1400


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        verify(CASES, p["cases_sha256"])
        for path, tag in p["pins"].items():
            verify(path, tag)
        return p
    source = handoff.freeze()
    build = READ(transplant.BUILD)
    verify(transplant.LOCK, build["protocol_sha256"])
    models = {STUDENT: build["artifacts"][STUDENT], DONOR: source["models"][DONOR]}
    if models[STUDENT]["parameters"] != source["parameters"]:
        raise ValueError("Changed the native checkpoint parameter class")
    toks = {r: Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json")) for r, spec in models.items()}
    earlier = recent.prior.SOURCE.arithmetic
    seen = earlier.read_exclusion()
    for book in (recent.BOOK, canon.BOOK):
        previous = READ(book)["ordinary"]
        seen.update(tuple(q["input_ids"]) for block in previous.values() for q in block)
    cases = {}
    for split in SPLITS:
        rows = list(author.rows(split))
        lookup = {q["id"]: q for q in rows}
        for q in rows:
            peer = lookup[q["peer"]]
            if (q["answer"] != peer["alternate"] or peer["answer"] != q["alternate"]
                    or peer["facts"] != q["facts"] or peer["premise"] != q["premise"]):
                raise ValueError("The natural target crossover must preserve all original facts")
            if handoff.probe.safety.outside_scope(q["question"]):
                raise ValueError(f"Only ordinary arithmetic is allowed: {q['id']}")
            q["prompt"] = canon.TEMPLATE.format(q["question"])
            ids = toks[STUDENT].encode(q["prompt"], add_special_tokens=False).ids
            if tuple(ids) in seen or ids != toks[DONOR].encode(q["prompt"], add_special_tokens=False).ids:
                raise ValueError(f"Prior exact overlap or incompatible tokenizer coordinates: {q['id']}")
            q["input_ids"] = ids
            seen.add(tuple(ids))
        cases[split] = sorted(rows, key=lambda q: (handoff.order("operation-fork-v1/" + q["pair"]), q["id"]))
    count = {split: len(rows) for split, rows in cases.items()}
    if count != {"dev": 24, "confirm": 16}:
        raise ValueError("Unexpected number of frozen complementary target questions")
    p = {k: source[k] for k in ("parameters", "stops", "batch", "archive_limits")}
    p["models"] = models
    p["counts"] = count
    p["maximum_pivot"] = MAX_PIVOT
    limit = handoff.layout(GROUP, p)[0]
    if any(len(q["input_ids"]) > limit for rows in cases.values() for q in rows):
        raise ValueError("A new natural prompt exceeds the retained official shape")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    PRIVATE(CASES, cases)
    files = (Path(__file__), Path(author.__file__), Path(recent.__file__), Path(canon.__file__),
             Path(handoff.__file__), recent.LOCK, recent.BOOK, canon.LOCK, canon.BOOK, transplant.LOCK,
             transplant.BUILD, handoff.LOCK, handoff.archive.old.CASES,
             Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/olmo_prefix_splice.py"))
    p.update(pins={str(path): sha(path) for path in files}, cases_sha256=sha(CASES),
             scope="Native fixed B8 BF16 decode with the known working canonical instruction. Freeze 12 newly authored "
                   "development pairs and 8 confirmation pairs before scoring. Each pair asks for two different "
                   "quantities on the same facts and has a shared author-verified base and opposite equal adjustments.",
             diagnostic="On each role and question identify the first pre-final expression using the certified base "
                        "and adjustment. Record exact equation support, bare natural final value, alternate value and EOS "
                        "separately. Replay the recipient's exact history at the independently recognized shared "
                        "subtotal and at the first one-token arithmetic operator. Both role and target may vary. "
                        "No future answer, operator or stop token is forced in the native continuation. When no "
                        "native wrong-operator complement qualifies, freeze an explicit switchability diagnostic from "
                        "successful native plus/minus pairs, at most four after one per family.",
             gate="Only three native wrong-to-correct donor operation-and-whole-answer rescues across at least two "
                  "families can justify testing finite actual action on the recipient. Require target-selective "
                  "response, same-history A/A, protected mirror and equal-dose opposite checks before fitting. "
                  "If the development gate fails, the 16 held questions may only be opened as a separate no-fit "
                  "frozen mechanistic replication, and remain ineligible for physical calibration.")
    write_json(LOCK, p)
    print(sha(LOCK), count, flush=True)
    return p


def packet(p, role, phase, data=None, bound=None):
    ref, raw = REPORT / f"{role}_{phase}.json", WORK / f"{role}_{phase}.json"
    if data is not None:
        PRIVATE(raw, data)
        value = {"protocol": sha(LOCK), "model": p["models"][role], "raw": str(raw), "sha256": sha(raw)}
        if bound is not None:
            value["bound"] = {"path": str(bound), "sha256": sha(bound)}
        write_json(ref, value)
        return data
    rec = READ(ref)
    verify(LOCK, rec["protocol"])
    verify(rec["raw"], rec["sha256"])
    if b := rec.get("bound"):
        verify(b["path"], b["sha256"])
    if rec["model"] != p["models"][role]:
        raise ValueError("Checkpoint identity changed in a frozen arithmetic trace")
    return READ(rec["raw"])


def tokenize(p, role):
    return Tokenizer.from_file(str(Path(p["models"][role]["path"]) / "tokenizer.json"))


def native(role, split, device):
    p = freeze()
    cases = READ(CASES)[split]
    model, tok = handoff.open_model(role, device, p)
    handoff.check_tokenizer(tok, cases)
    data = {}
    for k in range(0, len(cases), p["batch"]):
        label = f"natural_{split}_{k:02d}"
        if (REPORT / f"{role}_{label}.json").exists():
            raw = packet(p, role, label)
        else:
            raw = handoff.generation(model, tok, GROUP, cases[k:k+p["batch"]], p)
            packet(p, role, label, raw)
        data.update(raw)
    if data.keys() != {q["id"] for q in cases}:
        raise ValueError("The original native generation omitted a case")
    packet(p, role, f"natural_{split}", data)


def integer(text):
    return int(text.replace(",", "")) if text is not None else None


def semantic(text, q):
    # Numeric statements offset in this analysis correspond to the original emitted characters.
    flattened = text.replace(r"\(", "  ").replace(r"\)", "  ").replace(r"\[", "  ").replace(r"\]", "  ")
    marks = list(MARK.finditer(flattened))
    explicit_labels = [int(x["value"]) for x in marks if not x[0].lstrip().startswith(r"\boxed")]
    pos = next((x.start() for x in marks if not x[0].lstrip().startswith(r"\boxed")), len(text))
    equations = []
    premise = None
    a, opcode, b, result = q["premise"]
    for m in REL.finditer(flattened, 0, pos):
        left, right, out = (integer(m[x]) for x in ("a", "b", "c"))
        op = OPS[m["op"]]
        inputs = (left, right)
        if out == result and op == opcode and (inputs == (a,b) or (op in {"+", "*"} and inputs == (b,a))):
            premise = premise or {"text": m[0], "end": m.end()}
        if (op in {"+", "-"} and inputs == (q["base"], q["shift"])) or (
                op == "+" and inputs == (q["shift"], q["base"])):
            sign = 1 if op == "+" else -1
            equations.append({"text": m[0], "start": m.start(), "end": m.end(), "op_start": m.start("op"),
                              "op_end": m.end("op"), "sign": sign, "right_side": out,
                              "true_equality": out == q["base"] + q["shift"]*sign})
    return {"premise": premise, "equations": equations, "explicit_labels": explicit_labels}


def scored(q, raw, tok):
    text = tok.decode(raw["tokens"], skip_special_tokens=False)
    measure = semantic(text, q)
    labels = measure["explicit_labels"]
    measure["unique_exact_label"] = bool(labels) and set(labels) == {int(q["answer"])}
    measure["strict"] = bool(raw["strict"])
    measure["raw"] = raw["raw_correct"]
    measure["eos"] = raw["finish"] == "eos"
    measure["explicit_answer"] = raw["explicit_answer"]
    measure["strict_unambiguous"] = bool(raw["strict"]) and measure["unique_exact_label"]
    return measure


def cut_for(tok, tokens, i):
    lo, hi = 0, len(tokens)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(tokens[:mid], skip_special_tokens=False)) >= i:
            hi = mid
        else:
            lo = mid + 1
    return lo


def available(model, row, operation, tok, p):
    tokens = model["tokens"]
    start, end = operation["op_start"], operation["op_end"]
    k = cut_for(tok, tokens, end) - 1
    if not 1 <= k <= p["maximum_pivot"]:
        return None
    prior = tok.decode(tokens[:k], skip_special_tokens=False)
    action = tok.decode(tokens[k:k+1], skip_special_tokens=False)
    text = tok.decode(tokens, skip_special_tokens=False)
    if (len(prior) > start or text[len(prior):start].strip() or OPS.get(action.strip()) not in {"+", "-"}
            or (OPS[action.strip()] == "+") != (operation["sign"] > 0)):
        return None
    options = {}
    left_space = action[:-len(action.lstrip())]
    right_space = action[len(action.rstrip()):]
    for symbol, name in (("+", "plus"), ("-", "minus")):
        exact = left_space + symbol + right_space
        ids = tok.encode(exact, add_special_tokens=False).ids
        if len(ids) != 1 or tok.decode(ids, skip_special_tokens=False) != exact:
            return None
        options[name] = ids[0]
    selected = options["plus" if operation["sign"] == 1 else "minus"]
    if selected != tokens[k] or any(t in p["stops"] for t in options.values()):
        return None
    earliest = None
    if base := row["premise"]:
        i = cut_for(tok, tokens, base["end"])
        cut_text = tok.decode(tokens[:i], skip_special_tokens=False)
        if 0 < i < k and not text[base["end"]:len(cut_text)].strip() and (
                witness := semantic(cut_text, row["case"])["premise"]):
            earliest = {"prefix": tokens[:i], "text": witness["text"]}
    return {"prefix": tokens[:k], "actual": tokens[k], "options": options, "operation": operation, "earliest": earliest}


def pick(p, split):
    manifest, raw = REPORT / f"selection_{split}.json", WORK / f"selected_{split}.json"
    if manifest.exists():
        saved = READ(manifest)
        verify(LOCK, saved["protocol"])
        verify(raw, saved["selected_sha256"])
        for path, h in saved["inputs"].items():
            verify(path, h)
        return READ(raw)
    rows = READ(CASES)[split]
    native = {r: packet(p, r, f"natural_{split}") for r in ROLES}
    tok = {r: tokenize(p, r) for r in ROLES}
    info = {
        q["id"]: {"case": q} | {role: scored(q, native[role][q["id"]], tok[role]) for role in ROLES}
        for q in rows
    }
    family_lead, held = {}, []
    eligible, controls, inventory = [], [], {}
    for case in rows:
        key, peer = case["id"], case["peer"]
        rec, other = info[key][STUDENT], info[peer][STUDENT]
        pivot = available(native[STUDENT][key], rec | {"case": case}, rec["equations"][0], tok[STUDENT], p) if rec["equations"] else None
        fully_correct = lambda facts, row: bool(facts["equations"] and facts["equations"][0]["true_equality"]
                                and facts["equations"][0]["sign"] == row["sign"])
        info[key]["operator_exact_native"] = bool(pivot)
        donor_right = fully_correct(info[key][DONOR], case) and info[key][DONOR]["strict"]
        peer_right = fully_correct(other, info[peer]["case"]) and other["strict"]
        item = {"original": key, "peer": peer, "family": case["family"], "pair": case["pair"], "operator": pivot}
        if (pivot and pivot["operation"]["true_equality"] and pivot["operation"]["sign"] != case["sign"]
                and rec["eos"] and rec["explicit_answer"] == case["alternate"]
                and not any(eq["true_equality"] and eq["sign"] == case["sign"] for eq in rec["equations"])
                and donor_right and peer_right):
            eligible.append(item | {"kind": "natural_error"})
        if pivot and rec["strict"] and fully_correct(rec, case) and peer_right:
            controls.append(item | {"kind": "correct_control"})
        inventory[key] = {"recipient": {k: v for k, v in rec.items() if k != "explicit_labels"},
                          "donor": {k: v for k, v in info[key][DONOR].items() if k != "explicit_labels"},
                          "eligible_operand_token": bool(pivot), "donor_solved_correct_operation": donor_right,
                          "peer_solved_correct_operation": peer_right}
    eligible.sort(key=lambda x: handoff.order("operation-fork/error/" + x["original"]))
    controls.sort(key=lambda x: handoff.order("operation-fork/control/" + x["original"]))
    # Allow at most one direction per underlying pair. Favor a first case from each family.
    for record in (*eligible, *controls):
        if record["pair"] in {q["pair"] for q in held}:
            continue
        group = record["kind"], record["family"]
        held.append(record)
        family_lead.setdefault(group, record["pair"])
    priority = sorted(held, key=lambda row: (row["kind"] != "natural_error",
                     family_lead[row["kind"], row["family"]] != row["pair"]))
    picked = priority[:4]
    for item in picked:
        pivot = item["operator"]
        prefix = pivot["prefix"]
        shared = prefix + (pivot["earliest"]["prefix"] if pivot["earliest"] else [])
        if any(tok[DONOR].id_to_token(i) != tok[STUDENT].id_to_token(i) for i in shared + list(pivot["options"].values())):
            raise ValueError("Role tokenizer changed one copied arithmetic coordinate")
    native_counts = {r: {
        "n": len(rows), "strict": sum(x[r]["strict"] for x in info.values()),
        "raw": sum(x[r]["raw"] for x in info.values()), "eos": sum(x[r]["eos"] for x in info.values()),
        "strict_unambiguous_terminal_line": sum(x[r]["strict_unambiguous"] for x in info.values()),
        "verified_first_operation": sum(fully_correct(x[r], x["case"]) for x in info.values()),
        "observed_any_first_operation": sum(bool(x[r]["equations"]) for x in info.values()),
        "true_opposite_first_operation": sum(bool(x[r]["equations"]) and x[r]["equations"][0]["true_equality"]
                                              and x[r]["equations"][0]["sign"] != x["case"]["sign"] for x in info.values()),
    } for r in ROLES}
    PRIVATE(raw, picked)
    receipts = tuple(REPORT / f"{r}_natural_{split}.json" for r in ROLES)
    document = {"protocol": sha(LOCK), "selected_sha256": sha(raw),
                "inputs": {str(x): sha(x) for x in receipts}, "native": native_counts,
                "candidate_wrong_donor_pairs": len(eligible), "candidate_correct_matched_directions": len(controls),
                "selected": [{k: x[k] for k in ("original", "peer", "family", "kind")} for x in picked],
                "inventory": inventory}
    write_json(manifest, document)
    print("native and operation selection", split, native_counts, "wrong", len(eligible), "controls", len(controls),
          "selected", document["selected"], flush=True)
    return picked


@dataclass
class OperationHistory(Splice):
    alternatives: dict = field(default_factory=dict)
    native_action: int | None = None
    gaps: dict = field(default_factory=dict)

    def choice(self, winner, logits):
        if len(self.emitted) == len(self.forced_tokens) and tuple(self.emitted) == self.forced_tokens:
            self.native_action = winner
            self.gaps = {op: float(logits[i].float() - logits[winner].float()) for op, i in self.alternatives.items()}
        return super().choice(winner, logits)


def replay(role, split, device):
    p = freeze()
    chosen = pick(p, split)
    lock = REPORT / f"selection_{split}.json"
    if not chosen:
        packet(p, role, f"replayed_{split}", {}, lock)
        return
    rows = READ(CASES)[split]
    normal = packet(p, role, f"natural_{split}")
    model, tok = handoff.open_model(role, device, p)
    handoff.check_tokenizer(tok, rows)
    all_results = {}
    for mode in ("operator", "subtotal"):
        scope = {}
        for item in chosen:
            point = item["operator"]
            if mode == "subtotal" and point["earliest"] is None:
                continue
            for side in ("original", "peer"):
                ident = item[side]
                scope[ident] = point if mode == "operator" else point["earliest"]
        phase_results = {}
        for k in range(0, len(rows), p["batch"]):
            part = rows[k:k+p["batch"]]
            current = {q["id"]: scope[q["id"]] for q in part if q["id"] in scope}
            if not current:
                continue
            label = f"replay_{split}_{mode}_{k:02d}"
            ref = REPORT / f"{role}_{label}.json"
            if ref.exists():
                out = packet(p, role, label)
            else:
                profiles = {q["id"]: Splice() for q in part}
                for ident, event in current.items():
                    profiles[ident] = OperationHistory((), normal[ident]["tokens"][0], tuple(event["prefix"]),
                                                       alternatives=event.get("options", {}))
                result = handoff.generation(model, tok, GROUP, part, p, profiles)
                out = {ident: result[ident] | {"next_native": profiles[ident].native_action,
                                               "operator_margins": profiles[ident].gaps} for ident in current}
                packet(p, role, label, out, lock)
            for ident, event in current.items():
                real = out[ident]
                end = len(event["prefix"])
                if (real["applied"] != event["prefix"] or real["tokens"][:end] != event["prefix"]
                        or real["tokens"][end:end+1] not in ([], [real["next_native"]])):
                    raise ValueError("Native arithmetic replay lost its exact shared prefix or causal action")
            phase_results.update(out)
        all_results[mode] = phase_results
    packet(p, role, f"replayed_{split}", all_results, lock)


def result(split):
    p = freeze()
    chosen = pick(p, split)
    tok = {r: tokenize(p, r) for r in ROLES}
    cases = {q["id"]: q for q in READ(CASES)[split]}
    obs = {r: packet(p, r, f"replayed_{split}") for r in ROLES}
    native = packet(p, STUDENT, f"natural_{split}")
    rows = []
    for item in chosen:
        entry = {k: item[k] for k in ("family", "kind", "original", "peer")}
        for mode in ("operator", "subtotal"):
            if item["original"] not in obs[STUDENT].get(mode, {}):
                continue
            point = item["operator"] if mode == "operator" else item["operator"]["earliest"]
            prefix = point["prefix"]
            arms = {}
            for role in ROLES:
                arms[role] = {}
                for side in ("original", "peer"):
                    key = item[side]
                    raw = obs[role][mode][key]
                    q = cases[key]
                    evaluation = scored(q, raw, tok[role])
                    end = len(tok[role].decode(prefix, skip_special_tokens=False))
                    new = [r for r in evaluation["equations"] if r["op_start"] >= end]
                    action = raw["next_native"]
                    picked = None if action is None else tok[role].decode([action], skip_special_tokens=False)
                    arms[role][side] = {
                        "next_native_token": action, "next_native_text": picked,
                        "next_operator_retrieved": OPS.get(picked.strip()) if picked else None,
                        "operator_margins": raw["operator_margins"], "first_free_equation": next(iter(new), None),
                        "correct_first_free_equation": bool(new and new[0]["true_equality"] and new[0]["sign"] == q["sign"]),
                        "same_as_own_native": role == STUDENT and raw["tokens"] == native[key]["tokens"]
                        and raw["finish"] == native[key]["finish"],
                        **{k: evaluation[k] for k in ("raw", "strict", "eos", "explicit_answer", "strict_unambiguous")},
                    }
            entry[mode] = {"prefix_tokens": len(prefix), "arms": arms}
        primary = entry["operator"]["arms"]
        expected = "+" if cases[item["original"]]["sign"] == 1 else "-"
        counter = "-" if expected == "+" else "+"
        donor = primary[DONOR]
        trusted = (primary[STUDENT]["original"]["same_as_own_native"]
                   and donor["original"]["next_operator_retrieved"] == expected
                   and donor["peer"]["next_operator_retrieved"] == counter
                   and all(o["correct_first_free_equation"] and o["strict"] for o in donor.values()))
        entry["qualified_native_error_rescue"] = item["kind"] == "natural_error" and trusted
        entry["donor_both_same_history_native_correct"] = trusted
        rows.append(entry)
    hits = [q for q in rows if q["qualified_native_error_rescue"]]
    report = {"protocol": sha(LOCK), "split": split, "rows": rows, "qualified_rescues": len(hits),
              "physical_next_gate": len(hits) >= 3 and len({q["family"] for q in hits}) >= 2}
    write_json(REPORT / f"result_{split}.json", report)
    print(split, "operator pairs", len(rows), "qualified", len(hits), "gate", report["physical_next_gate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "native", "pick", "replay", "score"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    plan = freeze()
    if args.action == "native":
        native(args.role, args.split, args.device)
    elif args.action == "pick":
        pick(plan, args.split)
    elif args.action == "replay":
        replay(args.role, args.split, args.device)
    elif args.action == "score":
        result(args.split)
