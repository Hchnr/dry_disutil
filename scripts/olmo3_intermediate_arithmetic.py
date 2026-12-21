"""Native teacher probes on counterfactual intermediate arithmetic completions."""

import argparse
import hashlib
import re
from pathlib import Path
from random import Random

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import olmo3_causal_late_margin_fit as old
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = old.probe, old.probe.BASE
REPORT, WORK = BASE.REPORT / "intermediate_arithmetic_transfer", BASE.WORK / "intermediate_arithmetic_transfer"
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"
MATCH = REPORT / "admitted.json"
MAX_NUMERAL = 10
BATCH, WIDTH, CAP = 8, 128, 1536
NUMBER = re.compile(r"^(?P<opening>\s*(?:\$|\\\()?\s*)(?P<value>[0-9]+(?:,[0-9]{3})*)(?P<tail>(?:[.\s$;)\\]|,\s).*)", re.DOTALL)
PREFIX_NUMBER = re.compile(r"^(?P<opening>\s*(?:\$|\\\()?\s*)(?P<value>[0-9]+(?:,[0-9]{3})*)$")
ROLES = ("mixed", "anchor", "think")


def rank(text):
    return hashlib.sha256(f"intermediate-arithmetic-v1/{text}".encode()).digest()


def cases():
    rng = Random(202612214926)
    rows = []
    for family in ("warehouse", "theater", "garden", "route", "orders", "printing"):
        for j in range(9):
            a0, b = rng.randint(113, 387), rng.randint(20, 91)
            q, other = rng.randint(71, 595), rng.randint(20, 70)
            pair = f"mid-product/{family}/{j:02d}"
            for delta in (0, 1):
                a = a0 + delta
                product = a * b
                if family == "warehouse":
                    problem = f"A warehouse receives {a} cartons of {b} notebooks each. Later it ships {q} notebooks. How many notebooks remain?"
                    hint, value = "Number received", product - q
                elif family == "theater":
                    problem = f"Each of two halls has {a} rows of {b} chairs. There are also {q} movable chairs shared by the halls. How many chairs are there in total?"
                    hint, value = "Number in one hall", 2 * product + q
                elif family == "garden":
                    problem = f"A rectangular plot measures {a} m by {b} m. A second small plot covers {q} square meters. A path occupies {other} square meters of the two plots. How many square meters are left for plants?"
                    hint, value = "Area of the rectangular plot", product + q - other
                elif family == "route":
                    problem = f"A bus travels {b} km each day for {a} days and makes an additional {q}-km trip. How many kilometers does it travel in the two parts combined?"
                    hint, value = "Distance for the regular days", product + q
                elif family == "orders":
                    problem = f"A seller has {a} orders for {b} items per order, then receives {other} more orders for two items per order. How many items are in all these orders?"
                    hint, value = "Items in the first group", product + 2 * other
                else:
                    problem = f"A print shop makes {a} bundles of {b} pages, and repeats this complete print job three times in all. It then discards {q} damaged pages. How many pages remain?"
                    hint, value = "Pages in the first print job", 3 * product - q
                prefix = f"{hint}: {a} * {b} ="
                prompt = ("Solve the arithmetic problem. Continue the unfinished intermediate calculation by writing "
                          "its missing decimal integer first. Then finish solving the entire problem and give the "
                          f"exact final value on a separate line headed Answer:.\n\n{problem}\n\nWork so far:\n{prefix}")
                rows.append({"id": f"{pair}/{delta}", "peer": f"{pair}/{1 - delta}", "pair": pair, "family": family,
                             "question": problem, "prompt": prompt, "subtotal": product, "gold": str(value),
                             "operands": [a, b], "checkpoint": prefix})
    return sorted(rows, key=lambda r: rank(r["id"]))


def freeze():
    if LOCK.exists():
        p = probe.fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(CASES, p["case_sha256"])
        return p
    old_plan = probe.freeze()
    model = old_plan["model"]
    tok = Tokenizer.from_file(str(Path(model["path"]) / "tokenizer.json"))
    rows = cases()
    for q in rows:
        q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
        if len(q["input_ids"]) > WIDTH or probe.safety.outside_scope(q["question"]) or str(q["subtotal"]) == q["gold"]:
            raise ValueError(f"Invalid intermediate prefix {q['id']}")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, rows)
    p = {"pins": {str(f): sha(f) for f in (Path(__file__), probe.LOCK,
                                             Path("src/drydistill/olmo_fixed_shape_decode.py"),
                                             Path("src/drydistill/olmo_decode.py"))},
         "case_sha256": sha(CASES), "n": len(rows), "models": {"mixed": model, "anchor": old_plan["teachers"]["anchor"],
                                                              "think": old_plan["teachers"]["think"]},
         "intermediate_max_decode": MAX_NUMERAL, "cap": CAP, "stops": old_plan["stops"],
         "batch": BATCH, "width": WIDTH, "maximum_admitted": 24, "per_family": 4,
         "scope": "New ordinary school arithmetic, with equal prompt style and one changed operand per pair. "
                  "No held 56 or prior held predictions. Every prompt ends inside an intermediate multiplication; "
                  "its outcome cannot equal the final answer. Teacher native starts are recorded at identical "
                  "fixed physical B8 prefill and greedy states.",
         "admission": "Natural mixed gives a wrong completed subtotal. At least one actual teacher gives the "
                      "correct subtotal both on that prompt and its one-operand rewrite. Teacher correct and "
                      "contradictory sibling prefixes must have identical token count and nonnumeric opening, end "
                      "before a delimiter, and first teacher-versus-mixed divergence must have >=0.0625 native edge. "
                      "Select margin-independent stable IDs, at most four per family and 24 total.",
         "export_gate": "Three or more full strict gains in at least two families, actual selected teacher strict "
                        "on each counted gain, and paired sister-number control fails these exact same cases. "
                        "Require net positive against both free mixed and matched wrong-number action."}
    write_json(LOCK, p)
    return p


def packet(net, p):
    return FixedShapeDecoder(net, batch=BATCH, context=p["cap"] + p["width"], physical_batch=BATCH,
                             prompt_bucket=WIDTH, max_prompt=WIDTH)


def chunks(rows):
    return (rows[i:i + BATCH] for i in range(0, len(rows), BATCH))


def padded(run, inputs, cursors):
    empty = [0] * (BATCH - len(inputs))
    return run.step(inputs + empty, cursors + empty)[:len(inputs)]


def load(role, p, device):
    spec = p["models"][role]
    net = old.load(spec, device)
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    if sum(t.numel() for t in net.parameters()) != BASE.PARAMETERS:
        raise ValueError("The checkpoint changed its native parameter count")
    return net, tok


def ensure_tokens(rows, tokenizer):
    if any(r["input_ids"] != tokenizer.encode(r["prompt"], add_special_tokens=False).ids for r in rows):
        raise ValueError("One actual teacher changes a frozen input token sequence")


@torch.inference_mode()
def prefix(role, device):
    p = freeze()
    rows = probe.fit_read(CASES)
    model, tokenizer = load(role, p, device)
    ensure_tokens(rows, tokenizer)
    evidence = {}
    with decoder_layer_rope():
        run = packet(model, p)
        for group in chunks(rows):
            ids = [r["input_ids"] for r in group]
            values = run.prefill(ids, list(range(len(group))))
            tokens, logits = [[] for _ in group], [[] for _ in group]
            done = [False] * len(group)
            finals = [None] * len(group)
            for t in range(MAX_NUMERAL):
                winners = values.argmax(-1).tolist()
                top = values.float().topk(6, dim=-1)
                labels, scores = top.indices.tolist(), top.values.tolist()
                for i, winner in enumerate(winners):
                    if done[i]:
                        continue
                    if winner in p["stops"]:
                        done[i] = True
                        continue
                    tokens[i].append(winner)
                    logits[i].append({"native": winner, "top_ids": labels[i], "top_values": scores[i]})
                    text = tokenizer.decode(tokens[i], skip_special_tokens=False)
                    match = NUMBER.match(text)
                    if match:
                        expected = int(match["value"].replace(",", ""))
                        partial = tokens[i][:-1]
                        before = PREFIX_NUMBER.fullmatch(tokenizer.decode(partial, skip_special_tokens=False))
                        if before and int(before["value"].replace(",", "")) == expected:
                            finals[i] = {"value": expected, "opening": before["opening"], "tokens": partial}
                        done[i] = True
                if all(done):
                    break
                cursors = [len(seq) + t if not end else 0 for seq, end in zip(ids, done, strict=True)]
                send = [winner if not end else 0 for winner, end in zip(winners, done, strict=True)]
                padded(run, send, cursors)
                values = run.decode_logits[:len(group)]
            evidence.update({q["id"]: {"numeral": h, "observed": tok, "logits": z}
                             for q,h,tok,z in zip(group, finals, tokens, logits, strict=True)})
    write_json(REPORT / f"{role}_prefix.json", {"protocol_sha256": sha(LOCK), "model": p["models"][role], "rows": evidence})
    numeric = [x["numeral"] for x in evidence.values() if x["numeral"] is not None]
    good = sum(r["numeral"] is not None and r["numeral"]["value"] == q["subtotal"]
               for q, r in ((q, evidence[q["id"]]) for q in rows))
    print(role, len(numeric), "complete numerals", good, "right subtotal", flush=True)


def matched():
    p = freeze()
    if MATCH.exists():
        match = probe.fit_read(MATCH)
        verify(LOCK, match["protocol_sha256"])
        for f, digest in match["pins"].items():
            verify(f, digest)
        return match
    rows = probe.fit_read(CASES)
    cases_by_id = {r["id"]: r for r in rows}
    roles = {}
    pins = {}
    for r in ROLES:
        f = REPORT / f"{r}_prefix.json"
        d = probe.fit_read(f)
        verify(LOCK, d["protocol_sha256"])
        if set(d["rows"]) != set(cases_by_id):
            raise ValueError("A prefix arm has different paired cases")
        roles[r], pins[str(f)] = d["rows"], sha(f)
    eligible, counts, selected = [], {}, []
    for row in rows:
        key, peer, family = row["id"], row["peer"], row["family"]
        original = roles["mixed"][key]["numeral"]
        if original is None or original["value"] == row["subtotal"]:
            continue
        for teacher in ("anchor", "think"):
            native = roles[teacher][key]
            a, b = native["numeral"], roles[teacher][peer]["numeral"]
            if a is None or b is None or a["value"] != row["subtotal"] or b["value"] != cases_by_id[peer]["subtotal"]:
                continue
            if a["opening"] != b["opening"] or len(a["tokens"]) != len(b["tokens"]):
                continue
            first = next((i for i, (u,v) in enumerate(zip(original["tokens"], a["tokens"])) if u != v), None)
            if first is None:
                continue
            competing = original["tokens"][first]
            state = native["logits"][first]
            options = dict(zip(state["top_ids"], state["top_values"], strict=True))
            lower_margin = state["top_values"][0] - options.get(competing, state["top_values"][-1])
            if lower_margin < .0625:
                continue
            item = {"id": key, "family": family, "peer": peer, "teacher": teacher, "mixed_value": original["value"],
                    "correct_value": a["value"], "wrong_value": b["value"], "mixed_numeral": original["tokens"],
                    "correct": a["tokens"], "wrong": b["tokens"],
                    "first_divergence": first, "teacher_margin_lower_bound": lower_margin}
            eligible.append(item)
            if len(selected) < p["maximum_admitted"] and counts.get(family, 0) < p["per_family"]:
                selected.append(item)
                counts[family] = counts.get(family, 0) + 1
            break
    match = {"protocol_sha256": sha(LOCK), "pins": pins, "eligible": eligible, "selected": selected, "families": counts}
    write_json(MATCH, match)
    print("eligible exact teacher numeric contrast", len(eligible), "selected", len(selected), counts, flush=True)
    return match


@torch.inference_mode()
def make_responses(net, tokenizer, p, rows, forces):
    results = []
    with decoder_layer_rope():
        run = packet(net, p)
        for group in chunks(rows):
            ids = [r["input_ids"] for r in group]
            choices = run.prefill(ids, list(range(len(group)))).argmax(-1).tolist()
            paths = [[] for _ in group]
            endings = [None] * len(group)
            for i in range(p["cap"]):
                active, positions = [0] * len(group), [0] * len(group)
                for j, row in enumerate(group):
                    if endings[j] is not None:
                        continue
                    path = forces.get(row["id"], ())
                    token = path[i] if i < len(path) else choices[j]
                    if token in p["stops"]:
                        endings[j] = "eos"
                        continue
                    paths[j].append(token)
                    active[j], positions[j] = token, len(ids[j]) + i
                if all(q is not None for q in endings) or i + 1 == p["cap"]:
                    break
                choices = padded(run, active, positions)
            for q, path, ending in zip(group, paths, endings, strict=True):
                text = tokenizer.decode(path, skip_special_tokens=False)
                correct, score = BASE.score("math", q, text)
                results.append({"id": q["id"], "tokens": path, "finish": ending or "length", "correct": correct,
                                "strict": correct and ending == "eos", "score": score})
            print("complete responses", len(results), "of", len(rows), flush=True)
    return results


def sample(role, device):
    p = freeze()
    chosen = {r["id"]: r for r in matched()["selected"]}
    rows = [r for r in probe.fit_read(CASES) if r["id"] in chosen and (role not in ("anchor", "think")
                                                                      or chosen[r["id"]]["teacher"] == role)]
    source = "mixed" if role in ("correct", "wrong") else role
    model, tokenizer = load(source, p, device)
    ensure_tokens(rows, tokenizer)
    forces = {i: v[role] for i, v in chosen.items()} if role in ("correct", "wrong") else {}
    results = make_responses(model, tokenizer, p, rows, forces)
    path = WORK / f"{role}_generation.json"
    probe.safety.reserved.write_private(path, {"rows": results})
    write_json(REPORT / f"{role}_completion.json", {"protocol_sha256": sha(LOCK), "match_sha256": sha(MATCH),
                                                     "path": str(path), "sha256": sha(path), "n": len(results),
                                                     "strict": sum(r["strict"] for r in results)})


def stats():
    q = matched()
    receipts, outputs = {}, {}
    for role in ("mixed", "correct", "wrong", "anchor", "think"):
        info = probe.fit_read(REPORT / f"{role}_completion.json")
        verify(LOCK, info["protocol_sha256"])
        verify(MATCH, info["match_sha256"])
        verify(info["path"], info["sha256"])
        receipts[role] = info
        outputs[role] = {r["id"]: r for r in probe.fit_read(info["path"])["rows"]}
    cases = []
    for row in q["selected"]:
        key = row["id"]
        rs = [outputs[r][key] for r in ("mixed", "correct", "wrong", row["teacher"])]
        expected = (row["mixed_numeral"], row["correct"], row["wrong"], row["correct"])
        for arm, r, tokens in zip(("mixed", "correct", "wrong", "teacher"), rs, expected, strict=True):
            if r["tokens"][:len(tokens)] != tokens:
                raise ValueError(f"Arm selected a different numeral for {key}/{arm}")
        cases.append({"id": key, "family": row["family"], "teacher": row["teacher"],
                      "strict": dict(zip(("mixed", "correct", "wrong", "teacher"), (r["strict"] for r in rs), strict=True)),
                      "raw": dict(zip(("mixed", "correct", "wrong", "teacher"), (r["correct"] for r in rs), strict=True))})
    wins = [r for r in cases if r["strict"]["correct"] and not r["strict"]["mixed"]]
    supported = [r for r in wins if r["strict"]["teacher"] and not r["strict"]["wrong"]]
    totals = {r: sum(q["strict"][r] for q in cases) for r in ("mixed", "correct", "wrong", "teacher")}
    allowed = (len(supported) >= 3 and len({x["family"] for x in supported}) >= 2
               and totals["correct"] > max(totals["mixed"], totals["wrong"]))
    verdict = {"protocol_sha256": sha(LOCK), "match_sha256": sha(MATCH), "n": len(cases),
               "receipts": receipts, "outcomes": cases, "totals": totals, "supported": supported, "passed": allowed}
    write_json(REPORT / "result.json", verdict)
    print("totals", totals, "supported", [x["id"] for x in supported], "writeback gate", allowed, flush=True)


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
        matched()
    elif args.action == "sample":
        sample(args.role, args.device)
    else:
        stats()
