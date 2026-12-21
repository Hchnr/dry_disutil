"""Check source role directions on unrelated input functions and unseen spellings."""

import argparse
import fcntl
import random
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.code_test import check
from scripts import audit_olmo31_functional_code_branches as replay
from scripts import audit_olmo31_zero_based_code_branches as training
from scripts.ifeval_run import sha, verify, write_json

old = replay.old
REPORT = training.REPORT / "new_role_pairs"
WORK = training.WORK / "new_role_pairs"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
ARMS = ("natural", *replay.ARMS)


def independent_pairs():
    return (
        ("alert_positions", "items", ["^", ".", "?"], "equals the string '^'", "value == '^'", [True, False, False]),
        ("negative_positions", "deltas", [-3, 0, 1, -1], "is strictly negative", "value < 0", [True, False, False, True]),
        ("open_positions", "cells", [None, "x", ""], "is None", "value is None", [True, False, False]),
        ("ready_positions", "entries", [(0, False), (2, True), (0, True), (3, False)],
         "has True as its second item", "value[1] is True", [False, True, True, False]),
        ("empty_positions", "rows", [[], [1], [0, 3], [False]], "is an empty list", "not value", [True, False, False, False]),
        ("letter_positions", "words", ["", "ax", "ox", "at"], "starts with the letter 'a'",
         "value.startswith('a')", [False, True, False, True]),
    )


def freeze():
    previous = training.freeze()
    if LOCK.exists():
        plan = old.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    examples = random.Random(64976)
    tok, other = (Tokenizer.from_file(str(Path(previous["sources"][r]["path"]) / "tokenizer.json")) for r in old.ROLES)
    cases = []
    for name, arg, alphabet, rule, source, truths in independent_pairs():
        tests = [[], alphabet[:], list(reversed(alphabet)), [alphabet[0]]]
        tests.extend([[examples.choice(alphabet) for _ in range(examples.randrange(1, 13))] for _ in range(24)])
        for j, role in enumerate(("start", "end")):
            prompt = (f"def {name}({arg}):\n    \"\"\"Return the zero-based {role} positions of the maximal "
                      f"uninterrupted blocks of selected values, in increasing order. A value is selected if it "
                      f"{rule}. Return an empty list if there are no such positions.\"\"\"\n")
            reference = (f"    selected = [{source} for value in {arg}]\n    return [i for i, x in enumerate(selected) "
                         f"if x and ({'i == 0 or not selected[i-1]' if j == 0 else 'i == len(selected)-1 or not selected[i+1]'})]")
            expected = []
            for values in tests:
                bits = [truths[alphabet.index(x)] for x in values]
                extended = [False, *bits, False]
                expected.append([i for i, bit in enumerate(bits) if bit and not extended[i + 2*j]])
            assertions = [f"assert {name}({sample!r}) == {want!r}" for sample, want in zip(tests, expected, strict=True)]
            if check(prompt + reference, assertions) != "pass":
                raise ValueError("Independent role reference mismatch")
            item = {"id": f"{name}/{role}", "pair": name, "variant": role, "task": "humaneval", "family": "runs",
                    "question": prompt, "input_ids": tok.encode(prompt, add_special_tokens=False).ids,
                    "tests": assertions, "forks": {}, "arms": {"natural": []}}
            if item["input_ids"] != other.encode(prompt, add_special_tokens=False).ids:
                raise ValueError("Inconsistent new role input")
            for label, receiver, index in zip(replay.LABELS, ("points", "boundaries"), ("j", "idx"), strict=True):
                scaffold = (f"    {receiver} = []\n    marks = [False] + [{source} for value in {arg}] + [False]\n"
                            f"    for {index} in range(len({arg})):\n"
                            f"        if marks[{index} + 1] and not marks[{index} + ")
                start = tok.encode(scaffold, add_special_tokens=False).ids
                candidates = []
                for number in ("0", "2"):
                    x = tok.encode(scaffold + number, add_special_tokens=False).ids
                    if x[:-1] != start or x != other.encode(scaffold + number, add_special_tokens=False).ids:
                        raise ValueError("Not a new one-token functional fork")
                    candidates.append(x[-1])
                    if check(prompt + scaffold + number, assertions) == "pass":
                        raise ValueError("Provided functional scaffold passes")
                item["forks"][label] = {"start": start, "candidate": candidates, "role": j}
                item["arms"][label] = start
                if label == replay.LABELS[0]:
                    item["arms"]["correct_operator"] = start + [candidates[j]]
                    item["arms"]["opposite_operator"] = start + [candidates[1-j]]
            cases.append(item)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    old.SAVE(CASES, cases)
    sources = (Path(__file__), training.LOCK, training.REPORT / "result.json")
    plan = previous | {
        "pins": {str(path): sha(path) for path in sources}, "cases_sha256": sha(CASES), "arms": ARMS,
        "scope": "Freeze six new input functions in two functional roles with two new identifier schemes. "
                 "Old zero-based panel alone supplies the role direction and location. No new case, activation, "
                 "generation score, or teacher output may choose a direction. Compare source- and recipient-fit "
                 "vectors trained with one or two aliases, also removing spelling offsets in the training span.",
    }
    write_json(LOCK, plan)
    return plan


def hidden_states(folder, lock):
    states, evidence = {}, {}
    for role in old.ROLES:
        src = folder / role / "geometry.json"
        p = old.READ(src)
        verify(lock, p["protocol_sha256"])
        verify(Path(p["raw"]), p["sha256"])
        evidence[str(src)] = sha(src)
        states[role] = torch.load(p["raw"], weights_only=True)
    return states, evidence


def alternative(rows, chosen, remove):
    grouped = {(r["pair"], r["alias"], r["code_role"]): r["h"].double() for r in rows}
    pairs = sorted({r["pair"] for r in rows})
    deltas = [F.normalize(grouped[p, alias, 0] - grouped[p, alias, 1], dim=0)
              for alias in chosen for p in pairs]
    direction = torch.stack(deltas).mean(0)
    if remove:
        aliases = torch.stack([grouped[p, replay.LABELS[0], role] - grouped[p, replay.LABELS[1], role]
                               for p in pairs for role in (0, 1)])
        _, _, carrier = torch.linalg.svd(F.normalize(aliases, dim=-1), full_matrices=False)
        direction = direction - carrier.T @ (carrier @ direction)
    return F.normalize(direction, dim=0)


def summarize(plan):
    replay.summarize(plan)
    old_states, old_pins = hidden_states(training.REPORT, training.LOCK)
    new_states, new_pins = hidden_states(REPORT, LOCK)
    outcomes = {}
    for source in old.ROLES:
        arm = {}
        for label, aliases, remove in (("single", replay.LABELS[:1], False), ("paired", replay.LABELS, False),
                                       ("orthogonal", replay.LABELS, True)):
            u = alternative(old_states[source], aliases, remove)
            windows = {}
            for recipient in old.ROLES:
                center = {
                    alias: torch.stack([r["h"].double() for r in old_states[recipient] if r["alias"] == alias]).mean(0)
                    for alias in replay.LABELS
                }
                held = new_states[recipient]
                signed, individual = [], []
                for alias in replay.LABELS:
                    by_pair = {}
                    for r in held:
                        if r["alias"] != alias:
                            continue
                        selection = float(u @ (r["h"].double() - center[alias]))
                        by_pair.setdefault(r["pair"], {})[r["code_role"]] = selection
                        individual.append((selection > 0) == (r["code_role"] == 0))
                    for pair, labels in by_pair.items():
                        signed.append({"pair": pair, "alias": alias, "gap": labels[0] - labels[1]})
                windows[recipient] = {"matched_pairs_correct": sum(x["gap"] > 0 for x in signed), "pairs": len(signed),
                                      "absolute_cases_correct": sum(individual), "cases": len(individual),
                                      "held_contrasts": signed}
            arm[label] = windows
        outcomes[source] = arm
    write_json(REPORT / "direction_transfer.json", {"protocol_sha256": sha(LOCK), "sources": old_pins | new_pins,
                                                    "cross_teacher_and_alias": outcomes})
    for source, records in outcomes.items():
        for name, stats in records.items():
            print(source, name, {k: (v["matched_pairs_correct"], v["absolute_cases_correct"])
                                 for k, v in stats.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "report", *old.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    with patch.multiple(replay, LOCK=LOCK, REPORT=REPORT, WORK=WORK, CASES=CASES, ARMS=ARMS):
        for action in args.actions:
            if action == "freeze":
                print(sha(LOCK), flush=True)
            elif action == "report":
                summarize(p)
            else:
                with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    device = torch.device(f"cuda:{args.gpu}")
                    torch.cuda.set_device(device)
                    torch.backends.cuda.matmul.allow_tf32 = False
                    replay.run(p, action, device)
