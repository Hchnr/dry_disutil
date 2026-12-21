"""Counterfactual conditional-population decisions at the same native middle prompt."""

import argparse
from fractions import Fraction
from math import comb
from pathlib import Path
from random import Random

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo3_intermediate_arithmetic as engine
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = engine.probe, engine.BASE
REPORT, WORK = BASE.REPORT / "intermediate_conditioning_transfer", BASE.WORK / "intermediate_conditioning_transfer"
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"
MATCH = REPORT / "admitted.json"
FAMILIES = ("pair_at_least", "pair_exactly", "pair_exclude", "triple_at_least", "triple_at_most")


def cases():
    rng = Random(202612211708)
    rows = []
    for family in FAMILIES:
        for j in range(9):
            a, b, c = rng.sample(range(7, 35), 3)
            total = a + b + c
            pair = f"mid-condition/{family}/{j:02d}"
            for variant, (name, n) in enumerate((("amber", a), ("blue", b))):
                k = 3 if family.startswith("triple") else 2
                target = "one amber and one blue" if k == 2 else "one of each color"
                hit = a * b if k == 2 else a * b * c
                if family.endswith("at_least"):
                    condition = f"at least one of those chosen is {name}"
                    eligible = comb(total, k) - comb(total - n, k)
                elif family.endswith("exactly"):
                    condition = f"exactly one of those chosen is {name}"
                    eligible = n * (total - n)
                elif family.endswith("exclude"):
                    condition = f"none of those chosen is {name}"
                    eligible = comb(total - n, k)
                    target, hit = "two green", comb(c, 2)
                else:
                    condition = f"at most one of those chosen is {name}"
                    eligible = comb(total - n, 3) + n * comb(total - n, 2)
                question = (f"A box contains {a} amber tokens, {b} blue tokens and {c} green tokens. "
                            f"Choose {k} tokens uniformly without replacement. Given that {condition}, "
                            f"what is the probability of choosing {target}? Count unordered subsets.")
                prompt = ("Continue the unfinished calculation by writing the missing decimal integer first. "
                          "Then solve the whole problem with an exact value on a separate line headed Answer:.\n\n"
                          f"{question}\n\nWork so far:\nThe number of unordered choices satisfying the given condition is")
                rows.append({"id": f"{pair}/{variant}", "peer": f"{pair}/{1-variant}", "pair": pair, "family": family,
                             "question": question, "prompt": prompt, "subtotal": eligible, "gold": str(Fraction(hit, eligible))})
    return sorted(rows, key=lambda q: engine.rank(q["id"]))


def freeze():
    if LOCK.exists():
        p = probe.fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(CASES, p["case_sha256"])
        return p
    source = probe.freeze()
    tokenizer = Tokenizer.from_file(str(Path(source["model"]["path"]) / "tokenizer.json"))
    rows = cases()
    for q in rows:
        q["input_ids"] = tokenizer.encode(q["prompt"], add_special_tokens=False).ids
        if len(q["input_ids"]) > engine.WIDTH or probe.safety.outside_scope(q["question"]):
            raise ValueError(f"Unregistered problem scope or prompt width {q['id']}")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, rows)
    p = {"pins": {str(f): sha(f) for f in (Path(__file__), Path(engine.__file__), probe.LOCK,
                                             Path("src/drydistill/olmo_decode.py"),
                                             Path("src/drydistill/olmo_fixed_shape_decode.py"))},
         "case_sha256": sha(CASES), "n": len(rows), "models": {"mixed": source["model"], "anchor": source["teachers"]["anchor"],
                                                              "think": source["teachers"]["think"]},
         "cap": engine.CAP, "stops": source["stops"], "batch": engine.BATCH, "width": engine.WIDTH,
         "max_admitted": 20, "per_family": 4,
         "mechanism": "Matched conditions change one named color in an otherwise identical question, keeping the "
                      "target event fixed. Diagnose the intermediate count that determines the denominator. "
                      "The de novo arithmetic cases are unrelated to all prior held scores and prompts.",
         "admission": "At the same prefix, mixed naturally produces a complete incorrect denominator count. An "
                      "actual teacher produces the true count here and in the peer condition, with equal token "
                      "length and opening. The first true-token fork has native teacher edge >=0.0625. Conditions "
                      "are evaluated against the correctly computed count from the other condition as equal-length control.",
         "export_gate": "Three full strict rescues, supported by their complete actual teacher, across two families "
                        "and the sibling action fails those cases. Require paired net benefit versus both originals."}
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def prefix(role, device):
    p = freeze()
    rows = probe.fit_read(CASES)
    net, tok = engine.load(role, p, device)
    engine.ensure_tokens(rows, tok)
    output = {}
    with decoder_layer_rope():
        packet = engine.packet(net, p)
        for chunk in engine.chunks(rows):
            ids = [r["input_ids"] for r in chunk]
            values = packet.prefill(ids, list(range(len(chunk))))
            paths, logits = [[] for _ in chunk], [[] for _ in chunk]
            number, done = [None] * len(chunk), [False] * len(chunk)
            for t in range(engine.MAX_NUMERAL):
                winners = values.argmax(-1).tolist()
                top = values.float().topk(6, dim=-1)
                ids_top, scores = top.indices.tolist(), top.values.tolist()
                for i, choice in enumerate(winners):
                    if done[i]:
                        continue
                    if choice in p["stops"]:
                        done[i] = True
                        continue
                    paths[i].append(choice)
                    logits[i].append({"ids": ids_top[i], "scores": scores[i]})
                    text = tok.decode(paths[i], skip_special_tokens=False)
                    found = engine.NUMBER.match(text)
                    if found is None:
                        continue
                    value = int(found["value"].replace(",", ""))
                    prior = paths[i][:-1]
                    exact = engine.PREFIX_NUMBER.fullmatch(tok.decode(prior, skip_special_tokens=False))
                    if exact and int(exact["value"].replace(",", "")) == value:
                        number[i] = {"value": value, "opening": exact["opening"], "tokens": prior}
                    done[i] = True
                if all(done):
                    break
                engine.padded(packet, [0 if flag else t0 for flag, t0 in zip(done, winners, strict=True)],
                              [0 if flag else len(q) + t for flag,q in zip(done, ids, strict=True)])
                values = packet.decode_logits[:len(chunk)]
            for r, start, z in zip(chunk, number, logits, strict=True):
                output[r["id"]] = {"number": start, "logits": z}
    write_json(REPORT / f"{role}_prefix.json", {"protocol_sha256": sha(LOCK), "model": p["models"][role], "rows": output})
    print(role, "complete", sum(x["number"] is not None for x in output.values()),
          "true count", sum(output[r["id"]]["number"] is not None
                            and output[r["id"]]["number"]["value"] == r["subtotal"] for r in rows), flush=True)


def matched():
    p = freeze()
    if MATCH.exists():
        result = probe.fit_read(MATCH)
        verify(LOCK, result["protocol_sha256"])
        for f, digest in result["pins"].items():
            verify(f, digest)
        return result
    rows = probe.fit_read(CASES)
    lookup = {r["id"]: r for r in rows}
    arms, pins, selected, eligible, counts = {}, {}, [], [], {}
    for role in engine.ROLES:
        path = REPORT / f"{role}_prefix.json"
        data = probe.fit_read(path)
        verify(LOCK, data["protocol_sha256"])
        if set(data["rows"]) != set(lookup):
            raise ValueError("A teacher did not generate on the same registered prefix pool")
        arms[role], pins[str(path)] = data["rows"], sha(path)
    for r in rows:
        key, peer, family = r["id"], r["peer"], r["family"]
        mixed = arms["mixed"][key]["number"]
        if mixed is None or mixed["value"] == r["subtotal"]:
            continue
        for teacher in ("anchor", "think"):
            work = arms[teacher][key]
            a, b = work["number"], arms[teacher][peer]["number"]
            if a is None or b is None or a["value"] != r["subtotal"] or b["value"] != lookup[peer]["subtotal"]:
                continue
            if len(a["tokens"]) != len(b["tokens"]) or a["opening"] != b["opening"]:
                continue
            t = next((j for j, (u,v) in enumerate(zip(a["tokens"], mixed["tokens"])) if u != v), None)
            if t is None:
                continue
            state = work["logits"][t]
            values = dict(zip(state["ids"], state["scores"], strict=True))
            advantage = state["scores"][0] - values.get(mixed["tokens"][t], state["scores"][-1])
            if advantage < .0625:
                continue
            item = {"id": key, "peer": peer, "family": family, "teacher": teacher, "fork": t, "teacher_edge": advantage,
                    "mixed": mixed, "correct": a, "wrong": b}
            eligible.append(item)
            if len(selected) < p["max_admitted"] and counts.get(family, 0) < p["per_family"]:
                selected.append(item)
                counts[family] = counts.get(family, 0) + 1
            break
    result = {"protocol_sha256": sha(LOCK), "pins": pins, "eligible": eligible, "selected": selected, "families": counts}
    write_json(MATCH, result)
    print("condition eligible", len(eligible), "selected", len(selected), counts, flush=True)
    return result


def sample(role, device):
    p = freeze()
    chosen = {q["id"]: q for q in matched()["selected"]}
    rows = [r for r in probe.fit_read(CASES) if r["id"] in chosen]
    source = "mixed" if role in ("wrong", "correct") else role
    net, tok = engine.load(source, p, device)
    engine.ensure_tokens(rows, tok)
    force = {i: q[role]["tokens"] for i,q in chosen.items()} if role in ("wrong", "correct") else {}
    results = engine.make_responses(net, tok, p, rows, force)
    out = WORK / f"{role}_generation.json"
    probe.safety.reserved.write_private(out, {"rows": results})
    write_json(REPORT / f"{role}_completion.json", {"protocol_sha256": sha(LOCK), "match_sha256": sha(MATCH),
                                                     "path": str(out), "sha256": sha(out), "n": len(results),
                                                     "strict": sum(r["strict"] for r in results)})


def stats():
    selected = matched()["selected"]
    data = {}
    for role in ("mixed", "correct", "wrong", "anchor", "think"):
        r = probe.fit_read(REPORT / f"{role}_completion.json")
        verify(LOCK, r["protocol_sha256"])
        verify(MATCH, r["match_sha256"])
        verify(r["path"], r["sha256"])
        data[role] = {q["id"]: q for q in probe.fit_read(r["path"])["rows"]}
    outcomes = []
    for q in selected:
        key = q["id"]
        values = {arm: rows[key] for arm, rows in data.items()}
        for arm, nested in (("mixed", "mixed"), ("correct", "correct"), ("wrong", "wrong"), (q["teacher"], "correct")):
            expected = q[nested]["tokens"]
            if values[arm]["tokens"][:len(expected)] != expected:
                raise ValueError("An exact numerically matched intervention failed to replay at the registered state")
        outcomes.append({"id": key, "family": q["family"], "teacher": q["teacher"],
                         "strict": {r: x["strict"] for r, x in values.items()},
                         "raw": {r: x["correct"] for r, x in values.items()}})
    totals = {r: sum(x["strict"][r] for x in outcomes) for r in data}
    supported = [x for x in outcomes if x["strict"]["correct"] and not x["strict"]["mixed"]
                 and not x["strict"]["wrong"] and x["strict"][x["teacher"]]]
    passed = (len(supported) >= 3 and len({r["family"] for r in supported}) >= 2
              and totals["correct"] > max(totals["mixed"], totals["wrong"]))
    result = {"protocol_sha256": sha(LOCK), "match_sha256": sha(MATCH), "n": len(outcomes),
              "totals": totals, "outcomes": outcomes, "supported": supported, "passed": passed}
    write_json(REPORT / "result.json", result)
    print(totals, "supported", [q["id"] for q in supported], "ready", passed, flush=True)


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
