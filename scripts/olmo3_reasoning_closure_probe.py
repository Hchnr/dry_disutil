"""Test whether actual teachers terminate already-correct mixed continuations."""

import argparse
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo3_reasoning_opening_dev as opening
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = opening.probe, opening.BASE
REPORT, WORK = BASE.REPORT / "reasoning_closure_transfer", BASE.WORK / "reasoning_closure_transfer"
LOCK, STATES = REPORT / "protocol.json", WORK / "states.json"
BOUNDARIES, HORIZON = 3, 16


def order(key):
    return hashlib.sha256(f"reasoning-closure-v1/{key}".encode()).digest()


def freeze():
    source = opening.freeze()
    if LOCK.exists():
        q = probe.fit_read(LOCK)
        for f, digest in q["pins"].items():
            verify(f, digest)
        return q
    held = set(opening.admit()["admitted"])
    rows = sorted(probe.fit_read(opening.CASES), key=lambda r: order(r["id"]))
    additional, groups = [], {}
    for r in rows:
        family = r["family"]
        if r["id"] in held or groups.get(family, 0) == 2:
            continue
        additional.append(r["id"])
        groups[family] = groups.get(family, 0) + 1
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    record = {"pins": {str(f): sha(f) for f in (Path(__file__), opening.LOCK, opening.MATCH, Path(opening.__file__),
                                                 opening.REPORT / "mixed_development.json",
                                                 Path(BASE.scoring.__file__))},
              "additional": additional, "family_counts": groups, "opening_cases": sorted(held),
              "models": source["models"] | {"think": probe.freeze()["teachers"]["think"]},
              "max_finished_answer_declarations": BOUNDARIES, "teacher_search_steps_after_declaration": HORIZON,
              "criterion": "Separate prospective development mechanism. Use only new authored arithmetic, with no "
                           "held results. Inspect teacher EOS on exact original mixed histories after a fully "
                           "marked rational answer, with all base actions replicated. At most three declarations "
                           "and 16 subsequent native steps each. Treat independently answered wrong-number "
                           "histories as controls. To pursue physical export require at least three actual "
                           "teacher-supported correct capped cases across two families, and EOS support in a "
                           "smaller fraction of wrong-number controls."}
    write_json(LOCK, record)
    return record


def sample(device):
    p = freeze()
    q = opening.freeze()
    net = opening.old.load(p["models"]["mixed"], device)
    tok = Tokenizer.from_file(str(Path(p["models"]["mixed"]["path"]) / "tokenizer.json"))
    wanted = set(p["additional"])
    rows = [r for r in probe.fit_read(opening.CASES) if r["id"] in wanted]
    outputs = opening.generate(net, tok, q, rows, "math")
    path = WORK / "additional_raw.json"
    probe.safety.reserved.write_private(path, {"rows": outputs})
    write_json(REPORT / "additional_completion.json", {"protocol_sha256": sha(LOCK), "path": str(path),
                                                        "sha256": sha(path), "n": len(outputs),
                                                        "raw": sum(r["correct"] for r in outputs),
                                                        "strict": sum(r["strict"] for r in outputs)})


def finite_number_before_boundary(tokenizer, ids):
    s = BASE.scoring
    answer = tokenizer.decode(ids, skip_special_tokens=False).rsplit("</think>", 1)[-1]
    lines = list(s.DECLARATION.finditer(answer))
    if not lines:
        return None
    label = lines[-1]
    if label[0].startswith(r"\boxed"):
        content, end = s.box_content(answer, label.end())
        if content is None or not s.TRAILING_FORMAT.fullmatch(answer[end:]):
            return None
    elif "\n" not in answer[label.end():].lstrip():
        return None
    value = s.final_rational(answer)
    return str(value) if value is not None else None


def declare():
    p = freeze()
    saved = REPORT / "states_receipt.json"
    if saved.exists():
        receipt = probe.fit_read(saved)
        verify(LOCK, receipt["protocol_sha256"])
        verify(STATES, receipt["sha256"])
        return probe.fit_read(STATES)
    raw = {}
    for f in (opening.REPORT / "mixed_development.json", REPORT / "additional_completion.json"):
        q = probe.fit_read(f)
        verify(q["path"], q["sha256"])
        for row in probe.fit_read(q["path"])["rows"]:
            if row["id"] in raw:
                raise ValueError("A newly generated closure case reused a development item")
            raw[row["id"]] = row
    model = p["models"]["mixed"]
    tok = Tokenizer.from_file(str(Path(model["path"]) / "tokenizer.json"))
    results = []
    for example in probe.fit_read(opening.CASES):
        response = raw.get(example["id"])
        if response is None or response["strict"]:
            continue
        tokens = response["tokens"]
        windows, next_start = [], 1
        for t in range(1, len(tokens)):
            if t < next_start:
                continue
            value = finite_number_before_boundary(tok, tokens[:t])
            if value is None or (value == example["gold"]) != response["correct"]:
                continue
            windows.append(t)
            next_start = t + HORIZON
            if len(windows) == BOUNDARIES:
                break
        offsets = sorted({t for left in windows for t in range(left, min(left + HORIZON, len(tokens)))})
        if offsets:
            results.append({"case": example, "source_tokens": tokens, "boundary": windows, "offsets": offsets,
                            "correct_capped": response["correct"] and response["finish"] == "length"})
    probe.safety.reserved.write_private(STATES, results)
    write_json(saved, {"protocol_sha256": sha(LOCK), "sha256": sha(STATES), "n": len(results),
                      "correct_capped": sum(r["correct_capped"] for r in results),
                      "total_original": len(raw), "original_raw": sum(d["correct"] for d in raw.values()),
                      "original_strict": sum(d["strict"] for d in raw.values())})
    print("closure states", len(results), "correct candidates", sum(r["correct_capped"] for r in results), flush=True)
    return results


@torch.inference_mode()
def capture(role, device):
    p = freeze()
    dev = opening.freeze()
    rows = declare()
    model = opening.old.load(p["models"][role], device)
    tok = Tokenizer.from_file(str(Path(p["models"][role]["path"]) / "tokenizer.json"))
    for r in rows:
        q = r["case"]
        if tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]:
            raise ValueError("One actual endpoint changed the registered input tokens")
    data = {}
    with decoder_layer_rope():
        runner = opening.OpeningDecoder(model, dev)
        for group in opening.chunks(rows, dev["batch"]):
            prompt = [r["case"]["input_ids"] for r in group]
            runner.prefill(prompt, list(range(len(prompt))))
            selectors = [set(r["offsets"]) for r in group]
            for i in range(1, max(max(s) for s in selectors) + 1):
                steps = [r["source_tokens"][i - 1] if i <= max(s) else 0
                         for r, s in zip(group, selectors, strict=True)]
                places = [len(ids) + i - 1 if i <= max(s) else 0 for ids, s in zip(prompt, selectors, strict=True)]
                pad = [0] * (dev["batch"] - len(group))
                next_action = runner.step(steps + pad, places + pad)
                for j, (r, selected) in enumerate(zip(group, selectors, strict=True)):
                    if i not in selected:
                        continue
                    z = runner.decode_logits[j].float()
                    winner = next_action[j]
                    if role == "mixed" and winner != r["source_tokens"][i]:
                        raise ValueError("The base reference did not replay at a registered closure state")
                    stop = max((int(t) for t in dev["stops"]), key=lambda t: float(z[t]))
                    other = next(k for k in z.topk(4).indices.tolist() if k not in dev["stops"])
                    margin = float(z[stop] - z[other])
                    data.setdefault(r["case"]["id"], []).append({"position": i, "winner": winner,
                                                                   "eos": stop, "margin": margin})
            print("complete native cut group", role, len(data), len(rows), flush=True)
    write_json(REPORT / f"{role}_closure.json", {"protocol_sha256": sha(LOCK), "states_sha256": sha(STATES),
                                                "rows": data})


def stats():
    p = freeze()
    rows = declare()
    captured = {}
    for role in ("mixed", "anchor", "think"):
        q = probe.fit_read(REPORT / f"{role}_closure.json")
        verify(LOCK, q["protocol_sha256"])
        verify(STATES, q["states_sha256"])
        captured[role] = q["rows"]
    observed = []
    stops = opening.freeze()["stops"]
    for r in rows:
        key = r["case"]["id"]
        actual = captured["mixed"][key]
        if [q["position"] for q in actual] != r["offsets"] or any(q["winner"] in stops for q in actual):
            raise ValueError("Invalid parent replay receipt")
        actions = {}
        for role in ("anchor", "think"):
            part = captured[role][key]
            if [q["position"] for q in part] != r["offsets"]:
                raise ValueError("Teacher replay evaluated different contexts")
            possible = [q for q in part if q["winner"] in stops and q["margin"] >= .0625]
            if possible:
                actions[role] = possible[0]
        observed.append({"id": key, "family": r["case"]["family"], "correct_capped": r["correct_capped"],
                         "teacher_actions": actions, "tested": len(actual)})
    pos = [q for q in observed if q["correct_capped"]]
    neg = [q for q in observed if not q["correct_capped"]]
    supported = [q for q in pos if q["teacher_actions"]]
    negative_supported = sum(bool(q["teacher_actions"]) for q in neg)
    passed = (len(supported) >= 3 and len({r["family"] for r in supported}) >= 2 and bool(neg)
              and len(supported) / len(pos) > negative_supported / len(neg))
    result = {"protocol_sha256": sha(LOCK), "states_sha256": sha(STATES), "cases": observed,
              "supported": supported, "positive_cases": len(pos), "negative_cases": len(neg),
              "negative_supported": negative_supported, "passed": passed,
              "source_additional": len(p["additional"])}
    write_json(REPORT / "result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "sample", "declare", "capture", "stats"))
    cli.add_argument("--role", choices=("mixed", "anchor", "think"))
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        print(freeze()["family_counts"], sha(LOCK))
    elif args.action == "sample":
        sample(args.device)
    elif args.action == "declare":
        declare()
    elif args.action == "capture":
        capture(args.role, args.device)
    else:
        stats()
