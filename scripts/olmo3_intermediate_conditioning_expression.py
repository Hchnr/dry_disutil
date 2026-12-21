"""Native teacher actions expressed as a complete, safely evaluated count formula."""

import argparse
import ast
import re
from fractions import Fraction
from math import comb
from pathlib import Path

import torch

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo3_intermediate_arithmetic as engine
from scripts import olmo3_intermediate_conditioning_slot as slot
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = engine.probe, engine.BASE
REPORT, WORK = BASE.REPORT / "intermediate_conditioning_expression", BASE.WORK / "intermediate_conditioning_expression"
LOCK, MATCH = REPORT / "protocol.json", REPORT / "admitted.json"
MAX_ACTION = 40
OPEN = re.compile(r"^(?P<start>\s*(?:\$\$?|\\\(|\\\[)?\s*)")
END = re.compile(r"=|\\\)|\\\]|\$|[;\n]|\.(?![0-9])")
CHOOSE_TEX = re.compile(r"\\(?:binom|dbinom|tbinom)\s*\{\s*(\d+)\s*}\s*\{\s*(\d+)\s*}")
CHOOSE_CALL = re.compile(r"\b[Cc]\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")
FRAC = re.compile(r"\\(?:frac|dfrac|tfrac)\s*\{([^{}]+)}\s*\{([^{}]+)}")
ALLOWED = re.compile(r"[0-9.()+*/\- \t]+")


def choose(match):
    n, k = (int(x) for x in match.groups())
    if not 0 <= k <= n <= 120:
        raise ValueError("Out of scope school combination")
    return str(comb(n, k))


def exact(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = exact(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = exact(node.left), exact(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Pow) and b.denominator == 1 and 0 <= b <= 4:
            return a ** int(b)
    raise ValueError("Only the stated numeric school expressions may be evaluated")


def count(expression):
    try:
        s = CHOOSE_TEX.sub(choose, expression)
        s = CHOOSE_CALL.sub(choose, s)
        s = FRAC.sub(r"((\1)/(\2))", s)
        for a,b in (("×", "*"), ("−", "-"), ("÷", "/"), (r"\times", "*"), (r"\cdot", "*"),
                    (r"\div", "/"), (r"\left", ""), (r"\right", ""), (r"\,", ""), ("^", "**")):
            s = s.replace(a,b)
        s = s.strip()
        if not s or not ALLOWED.fullmatch(s) or "//" in s or len(s) > 150:
            return None
        value = exact(ast.parse(s, mode="eval").body)
        if value.denominator == 1 and 0 < value <= 1000000:
            return int(value)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None
    return None


def action(text):
    begin = OPEN.match(text).end()
    match = END.search(text, begin)
    if not match:
        return None
    body = text[begin:match.start()]
    number = count(body)
    if number is None:
        return None
    return {"value": number, "opening": text[:begin], "formula": body.strip()}


def freeze():
    prior = slot.read()
    if LOCK.exists():
        p = probe.fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(slot.CASES, p["case_sha256"])
        return p
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    q = {k: prior[k] for k in ("models", "batch", "width", "cap", "stops", "case_sha256")}
    files = (Path(__file__), slot.LOCK, slot.CASES, Path(slot.__file__), Path(engine.__file__))
    q.update(pins={str(f): sha(f) for f in files}, cap_numeric_action=MAX_ACTION, per_family=3, max_selected=15,
             scope="Same authored conditioning questions and explicitly anchored native D= starts. Treat a completed "
                   "numeric school count formula as the intermediate action. Evaluate only exact rational arithmetic "
                   "with bounded small combinations. Confirm native first fork and match actual teacher peer formulas "
                   "in token count without using any final response score to choose a case.",
             gate="At least three complete natural rescues in at least two distinct families, each supported by "
                  "the actual same-role teacher and failing its matched peer formula. Correct net strictly over both "
                  "natural mixed and peer formula controls before exporting any model.")
    write_json(LOCK, q)
    return q


@torch.inference_mode()
def prefix(role, device):
    p = freeze()
    rows = probe.fit_read(slot.CASES)
    model, tok = engine.load(role, p, device)
    engine.ensure_tokens(rows, tok)
    result = {}
    with decoder_layer_rope():
        run = engine.packet(model, p)
        for group in engine.chunks(rows):
            ids = [r["input_ids"] for r in group]
            z = run.prefill(ids, list(range(len(ids))))
            path, states = [[] for _ in group], [[] for _ in group]
            finished, answers = [False] * len(group), [None] * len(group)
            for t in range(MAX_ACTION):
                winners = z.argmax(dim=-1).tolist()
                top = z.float().topk(6, dim=-1)
                labels, values = top.indices.tolist(), top.values.tolist()
                for j,u in enumerate(winners):
                    if finished[j] or u in p["stops"]:
                        finished[j] = True
                        continue
                    path[j].append(u)
                    states[j].append({"labels": labels[j], "values": values[j]})
                    text = tok.decode(path[j], skip_special_tokens=False)
                    parsed = action(text)
                    if parsed is None:
                        continue
                    prior = tok.decode(path[j][:-1], skip_special_tokens=False)
                    start = OPEN.match(prior).end()
                    if count(prior[start:]) == parsed["value"]:
                        answers[j] = parsed | {"tokens": path[j][:-1]}
                    finished[j] = True
                if all(finished):
                    break
                engine.padded(run, [0 if f else u for f,u in zip(finished,winners,strict=True)],
                              [0 if f else len(x)+t for f,x in zip(finished,ids,strict=True)])
                z = run.decode_logits[:len(group)]
            for r,a,h,s in zip(group,answers,path,states,strict=True):
                result[r["id"]] = {"formula": a, "observed": h, "states": s}
    write_json(REPORT / f"{role}_expression.json", {"protocol_sha256": sha(LOCK), "model": p["models"][role],
                                                     "rows": result})
    print(role, "parsed", sum(x["formula"] is not None for x in result.values()), "right",
          sum(result[q["id"]]["formula"] is not None
              and result[q["id"]]["formula"]["value"] == q["subtotal"] for q in rows), flush=True)


def match():
    p = freeze()
    if MATCH.exists():
        d = probe.fit_read(MATCH)
        verify(LOCK, d["protocol_sha256"])
        for f,s in d["pins"].items():
            verify(f,s)
        return d
    rows = probe.fit_read(slot.CASES)
    q_by_id = {x["id"]: x for x in rows}
    arms, pins, eligible, chosen, families = {}, {}, [], [], {}
    for role in engine.ROLES:
        f = REPORT / f"{role}_expression.json"
        d = probe.fit_read(f)
        verify(LOCK, d["protocol_sha256"])
        arms[role], pins[str(f)] = d["rows"], sha(f)
    for q in rows:
        key, peer, family = q["id"], q["peer"], q["family"]
        mixed = arms["mixed"][key]["formula"]
        if mixed is None or mixed["value"] == q["subtotal"]:
            continue
        for teacher in ("anchor", "think"):
            a, b = arms[teacher][key]["formula"], arms[teacher][peer]["formula"]
            if (a is None or b is None or a["value"] != q["subtotal"] or b["value"] != q_by_id[peer]["subtotal"]
                    or len(a["tokens"]) != len(b["tokens"]) or a["opening"] != b["opening"]):
                continue
            fork = next((i for i,(u,v) in enumerate(zip(mixed["tokens"],a["tokens"])) if u != v), None)
            if fork is None:
                continue
            state = arms[teacher][key]["states"][fork]
            options = dict(zip(state["labels"],state["values"],strict=True))
            advantage = state["values"][0] - options.get(mixed["tokens"][fork], state["values"][-1])
            if advantage < .0625:
                continue
            out = {"id": key, "peer": peer, "family": family, "teacher": teacher, "fork": fork,
                   "teacher_margin_lower_bound": advantage, "mixed": mixed, "correct": a, "wrong": b}
            eligible.append(out)
            if len(chosen) < p["max_selected"] and families.get(family,0) < p["per_family"]:
                chosen.append(out)
                families[family] = families.get(family,0) + 1
            break
    d = {"protocol_sha256": sha(LOCK), "pins": pins, "eligible": eligible, "selected": chosen, "families": families}
    write_json(MATCH, d)
    print("eligible formula pairs", len(eligible), "selected", len(chosen), families, flush=True)
    return d


def generation(role, device):
    p = freeze()
    chosen = {r["id"]: r for r in match()["selected"]}
    rows = [r for r in probe.fit_read(slot.CASES) if r["id"] in chosen]
    net, tok = engine.load("mixed" if role in ("correct", "wrong") else role, p, device)
    engine.ensure_tokens(rows, tok)
    forces = {k: r[role]["tokens"] for k,r in chosen.items()} if role in ("correct", "wrong") else {}
    rows_out = engine.make_responses(net, tok, p, rows, forces)
    file = WORK / f"{role}_full.json"
    probe.safety.reserved.write_private(file, {"rows": rows_out})
    write_json(REPORT / f"{role}_full.json", {"protocol_sha256": sha(LOCK), "match_sha256": sha(MATCH), "path": str(file),
                                              "sha256": sha(file), "n": len(rows_out), "strict": sum(q["strict"] for q in rows_out)})


def stats():
    d = match()
    responses = {}
    for role in (*engine.ROLES, "correct", "wrong"):
        q = probe.fit_read(REPORT / f"{role}_full.json")
        verify(LOCK, q["protocol_sha256"])
        verify(MATCH, q["match_sha256"])
        verify(q["path"], q["sha256"])
        responses[role] = {r["id"]: r for r in probe.fit_read(q["path"])["rows"]}
    outcomes = []
    for a in d["selected"]:
        rows = {role: z[a["id"]] for role,z in responses.items()}
        for role, key in (("mixed","mixed"),("correct","correct"),("wrong","wrong"),(a["teacher"],"correct")):
            expected = a[key]["tokens"]
            if rows[role]["tokens"][:len(expected)] != expected:
                raise ValueError("A frozen symbolic action failed to replay")
        outcomes.append({"id": a["id"], "family": a["family"], "teacher": a["teacher"],
                         "strict": {role:q["strict"] for role,q in rows.items()},
                         "raw": {role:q["correct"] for role,q in rows.items()}})
    totals = {role:sum(q["strict"][role] for q in outcomes) for role in responses}
    rescues = [q for q in outcomes if q["strict"]["correct"] and q["strict"][q["teacher"]]
               and not q["strict"]["wrong"] and not q["strict"]["mixed"]]
    allowed = (len(rescues) >= 3 and len({r["family"] for r in rescues}) >= 2
               and totals["correct"] > max(totals["mixed"], totals["wrong"]))
    out = {"protocol_sha256": sha(LOCK), "match_sha256": sha(MATCH), "n": len(outcomes), "totals": totals,
           "cases": outcomes, "supported": rescues, "passed": allowed}
    write_json(REPORT / "result.json", out)
    print(totals, "supported", [r["id"] for r in rescues], "passed", allowed, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "prefix", "match", "sample", "stats"))
    cli.add_argument("--role", choices=("mixed", "anchor", "think", "correct", "wrong"))
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "prefix":
        prefix(args.role, args.device)
    elif args.action == "match":
        match()
    elif args.action == "sample":
        generation(args.role, args.device)
    else:
        stats()
