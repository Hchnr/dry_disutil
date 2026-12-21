"""Source-only freeze and replay for an explicitly computed pre-answer intermediate."""

import argparse
import fcntl
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import probe_olmo31_if_long_native_prefix as primary
from scripts.ifeval_run import sha, verify, write_json

LOCK = primary.REPORT / "intermediate_replay_protocol.json"
ROOT = primary.WORK / "intermediate"
NUMBER = r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
IDENTITY = re.compile(
    rf"(?<![\w.])(?P<a>{NUMBER})[ \t]*(?P<op>\\times|\\cdot|\\div|[+−×÷*/-])"
    rf"[ \t]*(?P<b>{NUMBER})[ \t]*=[ \t]*(?P<c>{NUMBER})(?!\d|[.,]\d)(?=[ \t]*(?:[\n.$,;)\\]|(?:so|and|which|is|of)\b|$))"
)


def calculate(match):
    a, b, c = (Fraction(match[k].replace(",", "")) for k in ("a", "b", "c"))
    sign = match["op"]
    if not a or not b or sign in ("/", "÷", r"\div") and abs(b) == 1:
        return False
    if sign == "+":
        out = a + b
    elif sign in ("-", "−"):
        out = a - b
    elif sign in ("*", "×", r"\times", r"\cdot"):
        out = a * b
    else:
        out = a / b
    return out == c


def freeze(rules, tok):
    raw_file = primary.WORK / "fixed_masked.json"
    teacher = primary.prior.case_map(primary.read_raw("fixed_masked")["rows"])
    cases = primary.prior.case_map(rules["cases"])
    rows, exclusions = {}, {}
    for i, q in cases.items():
        source = teacher[i]
        cap = min(256, len(source["tokens"]) // 2)
        if not source["strict_eos"] or cap < 64:
            exclusions[i] = "donor incorrect, capped, or too short"
            continue
        matched = None
        cap_text = tok.decode(source["tokens"][:cap], skip_special_tokens=False)
        identities = [
            m
            for m in IDENTITY.finditer(cap_text)
            if calculate(m) and not primary.prohibited(m.group(), Fraction(q["gold"]))
        ]
        for m in identities:
            if m.end() < len(tok.decode(source["tokens"][:64], skip_special_tokens=False)):
                continue
            for n in range(64, cap + 1):
                prefix = source["tokens"][:n]
                text = tok.decode(prefix, skip_special_tokens=False)
                if len(text) < m.end():
                    continue
                if not primary.prohibited(text, Fraction(q["gold"])) and not set(prefix) & set(
                    rules["stops"]
                ):
                    matched = {
                        "prefix": prefix,
                        "text": text,
                        "verified_equality": m.group(),
                        "donor_length": len(source["tokens"]),
                    }
                break
            if matched is not None:
                break
        if matched is None:
            exclusions[i] = (
                "no verified still-gold-free intermediate ending between 64 and half completion (max 256)"
            )
        else:
            rows[i] = matched
    control = tok.encode((primary.NEUTRAL + " ") * 8, add_special_tokens=False).ids
    for i, q in rows.items():
        n = len(q["prefix"])
        q["neutral_ids"] = control[:n]
        gold = Fraction(cases[i]["gold"])
        if len(q["neutral_ids"]) != n or primary.prohibited(
            tok.decode(q["neutral_ids"], skip_special_tokens=False), gold
        ):
            raise ValueError("The neutral continuation is not legal for every matched length")
        sources = sorted(
            (s for s, t in teacher.items() if s != i and t["strict_eos"] and len(t["tokens"]) >= 2 * n),
            key=lambda s: (
                abs(cases[i]["level"] - cases[s]["level"]),
                s.split("/")[0] != i.split("/")[0],
                primary.priority(i, s),
            ),
        )
        match = next(
            (
                k
                for k in sources
                if not primary.prohibited(
                    tok.decode(teacher[k]["tokens"][:n], skip_special_tokens=False), gold
                )
            ),
            None,
        )
        q["yoked_case"] = match
        q["yoked_ids"] = teacher[match]["tokens"][:n] if match else None
    record = {
        "primary_protocol_sha256": sha(primary.LOCK),
        "source_raw_sha256": sha(raw_file),
        "runner_sha256": sha(Path(__file__)),
        "rows": rows,
        "excluded": exclusions,
        "scope": "Supplementary mechanism audit on the same prospectively fresh math cases, not another independent holdout. Selected only with complete donor natural outputs before reading IF continuation outcomes. Supply the first verified nontrivial computed arithmetic identity after token 64, with no literal target gold or terminal marker and at most half the complete source or 256 tokens. Compare equal-length neutral and unrelated donor styles at exact original native IF cache.",
    }
    if LOCK.exists() and primary.read(LOCK) != record:
        raise ValueError("The source-only intermediate replay protocol changed")
    if not LOCK.exists():
        write_json(LOCK, record)
    print("verified intermediate source-only lock", sha(LOCK), "eligible", len(rows), flush=True)
    return record


def summarize(record):
    original = primary.prior.case_map(primary.read_raw("if_teacher")["rows"])
    roles = ("intermediate", "intermediate_neutral", "intermediate_yoked")
    raw = {r: primary.read(ROOT / f"{r}.json") for r in roles}
    for a in raw.values():
        verify(LOCK, a["replay_protocol_sha256"])
    rows = {k: primary.prior.case_map(v["rows"]) for k, v in raw.items()}
    ids = list(record["rows"])
    paired = [i for i in ids if record["rows"][i]["yoked_ids"] is not None]
    for role, body in rows.items():
        excluded = set(original) - set(paired if role == "intermediate_yoked" else ids)
        if any(
            body[i]["tokens"] != original[i]["tokens"] or body[i]["finish"] != original[i]["finish"]
            for i in excluded
        ):
            raise ValueError("An unmodified companion native trajectory was changed")
    stats = {}
    for role, body in ({"if_teacher": original} | rows).items():
        use = paired if role == "intermediate_yoked" else ids
        a = [body[i] for i in use]
        stats[role] = {
            "n": len(a),
            "strict_eos": sum(x["strict_eos"] for x in a),
            "eos": sum(x["finish"] == "eos" for x in a),
            "free_arithmetic": sum(x["free_arithmetic_marker"] for x in a),
            "median_free_tokens": float(np.median([len(x["free_tokens"]) for x in a])) if a else None,
            "successful_ids": [i for i in use if body[i]["strict_eos"]],
        }
    out = {
        "replay_protocol_sha256": sha(LOCK),
        "count": stats,
        "paired_yoked_ids": paired,
        "raw_sha256": {r: sha(ROOT / f"{r}.json") for r in roles},
    }
    write_json(primary.REPORT / "intermediate_results.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    args = cli.parse_args()
    plan, data = primary.freeze()
    spec = data["models"]["if_teacher"]
    tokenizer = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    selected = freeze(data, tokenizer)
    if args.stage == "run" and selected["rows"]:
        with primary.prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(4)
            torch.cuda.set_device(primary.prior.GPU)
            primary.selection.old.verify_weights(spec)
            model = primary.prior.load_model(Path(spec["path"]), primary.prior.GPU)
            prior_work, prior_lock = primary.WORK, primary.REPLAY
            try:
                ROOT.mkdir(parents=True, exist_ok=True)
                primary.WORK, primary.REPLAY = ROOT, LOCK
                for arm, key in (
                    ("intermediate", "prefix"),
                    ("intermediate_neutral", "neutral_ids"),
                    ("intermediate_yoked", "yoked_ids"),
                ):
                    primary.native(
                        plan,
                        data,
                        "if_teacher",
                        arm,
                        model,
                        tokenizer,
                        {i: q[key] for i, q in selected["rows"].items() if q[key] is not None},
                    )
            finally:
                primary.WORK, primary.REPLAY = prior_work, prior_lock
        summarize(selected)
