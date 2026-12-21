"""Repeat the frozen conditional cases with a distinct explicit decimal slot."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo3_intermediate_arithmetic as engine
from scripts import olmo3_intermediate_conditioning as sentence
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = engine.probe, engine.BASE
REPORT, WORK = BASE.REPORT / "intermediate_conditioning_slot", BASE.WORK / "intermediate_conditioning_slot"
LOCK, CASES, MATCH = REPORT / "protocol.json", WORK / "cases.json", REPORT / "admitted.json"


def read():
    prior = sentence.freeze()
    if LOCK.exists():
        p = probe.fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(CASES, p["case_sha256"])
        return p
    result = sentence.matched()
    if result["selected"]:
        raise ValueError("Decimal-slot recovery is defined only for the failed free-form interface")
    rows = probe.fit_read(sentence.CASES)
    tokenizer = Tokenizer.from_file(str(Path(prior["models"]["mixed"]["path"]) / "tokenizer.json"))
    for r in rows:
        old_prefix, _, _ = r["prompt"].partition("\n\nWork so far:")
        r["prompt"] = old_prefix + "\n\nWork so far:\nNumber of eligible unordered outcomes D (decimal integer) ="
        r["input_ids"] = tokenizer.encode(r["prompt"], add_special_tokens=False).ids
        if len(r["input_ids"]) > prior["width"]:
            raise ValueError(f"Changed prompt exceeds the originally registered native shape {r['id']}")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, rows)
    p = {k: prior[k] for k in ("models", "batch", "width", "cap", "stops", "max_admitted", "per_family", "admission", "export_gate")}
    pins = (Path(__file__), Path(engine.__file__), Path(sentence.__file__), sentence.LOCK, sentence.CASES, sentence.MATCH)
    p.update(pins={str(f): sha(f) for f in pins}, case_sha256=sha(CASES), n=len(rows),
             scope="Same 90 previously frozen conditioning questions and pairings. Only replace the free-form terminal "
                   "sentence with an explicit decimal equation slot. No full answer, role weights, gate, or cases change.")
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def profile(role, device):
    p = read()
    rows = probe.fit_read(CASES)
    model, tokenizer = engine.load(role, p, device)
    engine.ensure_tokens(rows, tokenizer)
    evidence = {}
    with decoder_layer_rope():
        run = engine.packet(model, p)
        for group in engine.chunks(rows):
            ids = [r["input_ids"] for r in group]
            z = run.prefill(ids, list(range(len(ids))))
            path, tape = [[] for _ in group], [[] for _ in group]
            done, numbers = [False] * len(group), [None] * len(group)
            for offset in range(engine.MAX_NUMERAL):
                action = z.argmax(dim=-1).tolist()
                details = z.float().topk(6, dim=-1)
                for j,t in enumerate(action):
                    if done[j] or t in p["stops"]:
                        done[j] = True
                        continue
                    tape[j].append(dict(zip(details.indices[j].tolist(), details.values[j].tolist(), strict=True)))
                    path[j].append(t)
                    text = tokenizer.decode(path[j], skip_special_tokens=False)
                    found = engine.NUMBER.match(text)
                    if found is None:
                        continue
                    before = tokenizer.decode(path[j][:-1], skip_special_tokens=False)
                    value = int(found["value"].replace(",", ""))
                    exact = engine.PREFIX_NUMBER.fullmatch(before)
                    if exact and int(exact["value"].replace(",", "")) == value:
                        numbers[j] = {"value": value, "opening": exact["opening"], "tokens": path[j][:-1]}
                    done[j] = True
                if all(done):
                    break
                engine.padded(run, [0 if flag else u for flag, u in zip(done, action, strict=True)],
                              [0 if flag else len(x) + offset for flag, x in zip(done, ids, strict=True)])
                z = run.decode_logits[:len(ids)]
            for q,n,m,s in zip(group, numbers, path, tape, strict=True):
                evidence[q["id"]] = {"number": n, "observed": m, "scores": s}
    write_json(REPORT / f"{role}_prefix.json", {"protocol_sha256": sha(LOCK), "rows": evidence, "model": p["models"][role]})
    print(role, "standalone decimals", sum(x["number"] is not None for x in evidence.values()), "exact",
          sum(x["number"] is not None and x["number"]["value"] == row["subtotal"]
              for row in rows for x in (evidence[row["id"]],)), flush=True)


def match():
    p = read()
    if MATCH.exists():
        q = probe.fit_read(MATCH)
        verify(LOCK, q["protocol_sha256"])
        for f, digest in q["pins"].items():
            verify(f, digest)
        return q
    rows = probe.fit_read(CASES)
    lookup = {r["id"]: r for r in rows}
    traces, pins = {}, {}
    for role in engine.ROLES:
        f = REPORT / f"{role}_prefix.json"
        q = probe.fit_read(f)
        verify(LOCK, q["protocol_sha256"])
        traces[role], pins[str(f)] = q["rows"], sha(f)
    eligible, selected, groups = [], [], {}
    for row in rows:
        key, peer, family = row["id"], row["peer"], row["family"]
        old = traces["mixed"][key]["number"]
        if old is None or old["value"] == row["subtotal"]:
            continue
        for role in ("anchor", "think"):
            initial = traces[role][key]
            gold, swapped = initial["number"], traces[role][peer]["number"]
            if (gold is None or swapped is None or gold["value"] != row["subtotal"]
                    or swapped["value"] != lookup[peer]["subtotal"] or len(gold["tokens"]) != len(swapped["tokens"])
                    or gold["opening"] != swapped["opening"]):
                continue
            first = next((t for t, (u,v) in enumerate(zip(old["tokens"], gold["tokens"])) if u != v), None)
            if first is None:
                continue
            native = {int(k): v for k, v in initial["scores"][first].items()}
            edge = max(native.values()) - native.get(old["tokens"][first], min(native.values()))
            if edge < .0625:
                continue
            item = {"id": key, "peer": peer, "family": family, "teacher": role, "fork": first, "teacher_edge": edge,
                    "mixed": old, "correct": gold, "wrong": swapped}
            eligible.append(item)
            if len(selected) < p["max_admitted"] and groups.get(family, 0) < p["per_family"]:
                selected.append(item)
                groups[family] = groups.get(family, 0) + 1
            break
    out = {"protocol_sha256": sha(LOCK), "pins": pins, "eligible": eligible, "selected": selected, "families": groups}
    write_json(MATCH, out)
    print("matched", len(eligible), "frozen full cases", len(selected), groups, flush=True)
    return out


def generation(role, device):
    p = read()
    actual = {r["id"]: r for r in match()["selected"]}
    rows = [q for q in probe.fit_read(CASES) if q["id"] in actual]
    model, tokenizer = engine.load("mixed" if role in ("correct", "wrong") else role, p, device)
    engine.ensure_tokens(rows, tokenizer)
    forcing = {i: r[role]["tokens"] for i,r in actual.items()} if role in ("correct", "wrong") else {}
    scored = engine.make_responses(model, tokenizer, p, rows, forcing)
    output = WORK / f"{role}_full.json"
    probe.safety.reserved.write_private(output, {"rows": scored})
    write_json(REPORT / f"{role}_full.json", {"protocol_sha256": sha(LOCK), "match_sha256": sha(MATCH),
                                               "path": str(output), "sha256": sha(output), "n": len(scored),
                                               "strict": sum(r["strict"] for r in scored)})


def stats():
    selected = match()["selected"]
    arms = {}
    for role in (*engine.ROLES, "correct", "wrong"):
        meta = probe.fit_read(REPORT / f"{role}_full.json")
        verify(LOCK, meta["protocol_sha256"])
        verify(MATCH, meta["match_sha256"])
        verify(meta["path"], meta["sha256"])
        arms[role] = {r["id"]: r for r in probe.fit_read(meta["path"])["rows"]}
    outcomes = []
    for x in selected:
        responses = {r: data[x["id"]] for r, data in arms.items()}
        for role, item in (("mixed", "mixed"), ("correct", "correct"), ("wrong", "wrong"), (x["teacher"], "correct")):
            expected = x[item]["tokens"]
            if responses[role]["tokens"][:len(expected)] != expected:
                raise ValueError("The fixed paired numeral did not reproduce under free decode")
        outcomes.append({"id": x["id"], "family": x["family"], "teacher": x["teacher"],
                         "strict": {r: data["strict"] for r,data in responses.items()},
                         "raw": {r: data["correct"] for r,data in responses.items()}})
    counts = {r: sum(q["strict"][r] for q in outcomes) for r in arms}
    supported = [r for r in outcomes if r["strict"]["correct"] and r["strict"][r["teacher"]]
                 and not r["strict"]["mixed"] and not r["strict"]["wrong"]]
    ready = (len(supported) >= 3 and len({r["family"] for r in supported}) >= 2
             and counts["correct"] > max(counts["mixed"], counts["wrong"]))
    d = {"protocol_sha256": sha(LOCK), "match_sha256": sha(MATCH), "n": len(outcomes),
         "counts": counts, "cases": outcomes, "supported": supported, "passed": ready}
    write_json(REPORT / "result.json", d)
    print(counts, "supported", [q["id"] for q in supported], "gate", ready, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "prefix", "match", "sample", "stats"))
    cli.add_argument("--role", choices=("mixed", "anchor", "think", "correct", "wrong"))
    cli.add_argument("--device", default="cuda:0")
    opts = cli.parse_args()
    if opts.action == "freeze":
        read()
        print(sha(LOCK))
    elif opts.action == "prefix":
        profile(opts.role, opts.device)
    elif opts.action == "match":
        match()
    elif opts.action == "sample":
        generation(opts.role, opts.device)
    else:
        stats()
