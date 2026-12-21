"""Replay an early native donor trajectory in full IF, then release generation."""

import argparse
import fcntl
import gc
import hashlib
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_if_anchor_fusion as selection
from scripts import olmo31_if_native_depth_clock as clock
from scripts import olmo31_if_residual_diffusion as residual
from scripts import probe_olmo31_if_reason_request as reason
from scripts.ifeval_run import sha, verify, write_json

REF, prior, read = selection.REF, selection.prior, selection.read
REPORT = REF.REPORT / "if_long_native_prefix"
WORK = prior.ROOT / "olmo31_if_long_native_prefix"
LOCK = REPORT / "protocol.json"
REPLAY = REPORT / "replay_protocol.json"
N = 64
SEED = 202612202747
NEUTRAL = (
    "Okay, let me work through this carefully. I want to identify the conditions and determine which facts "
    "will be useful. It helps to separate what is given from what needs to be found. I can organize the facts "
    "and decide how to relate the quantities. Then I should check that the reasoning follows the conditions "
    "and that each transformation remains valid. I will proceed in a clear order."
)
PLAIN_NUMBER = re.compile(r"(?<![\w])[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?![\w])")
TERMINAL = re.compile(
    r"\b(?:final\s+(?:answer|result)|answer\s+is|that\s+is\s+the\s+(?:answer|solution)|q\.e\.d\.)\b", re.IGNORECASE
)


def priority(namespace, key):
    return hashlib.sha256(f"native-long-prefix/{SEED}/{namespace}/{key}".encode()).digest()


def freeze():
    parent, reverse = selection.freeze()
    if LOCK.exists():
        data = read(LOCK)
        for p, digest in data["pins"].items():
            verify(Path(p), digest)
        return parent, data
    previous = [read(path) for path in (residual.LOCK, reason.LOCK, clock.LOCK)]
    excluded = (
        list(parent["dataset"]["math"])
        + reverse["math"]
        + previous[0]["math"]
        + [q for q in previous[1]["cases"] if q["family"] == "public_math"]
        + [q for q in previous[2]["math"] if q["id"].split("/")[0] in REF.math.SOURCES]
    )
    models = {r: reverse["models"][r] for r in ("if_teacher", "fixed_masked")}
    token = Tokenizer.from_file(str(Path(models["if_teacher"]["path"]) / "tokenizer.json"))
    other = Tokenizer.from_file(str(Path(models["fixed_masked"]["path"]) / "tokenizer.json"))
    ref = dict(parent)
    ref["dataset"] = parent["dataset"] | {"math": excluded}
    first, p1 = selection.fresh_math(token, ref)
    ref["dataset"] = ref["dataset"] | {"math": excluded + first}
    second, p2 = selection.fresh_math(token, ref)
    rows = first + second
    if len({q["id"] for q in rows}) != 16 or {q["id"] for q in rows} & {q["id"] for q in excluded}:
        raise ValueError("A native-prefix evaluation math task was used in an earlier experiment")
    if any(other.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in rows):
        raise ValueError("Not all independent MATH prompts share the two native tokenizers")
    neutral = token.encode(NEUTRAL, add_special_tokens=False).ids[:N]
    if len(neutral) != N or any(
        other.id_to_token(i) != token.id_to_token(i) for i in neutral + parent["stops"]
    ):
        raise ValueError("The fixed neutral prefix or real EOS is incompatible across models")
    paths = (
        p1
        | p2
        | {
            Path(__file__),
            Path(selection.__file__),
            selection.LOCK,
            residual.LOCK,
            reason.LOCK,
            clock.LOCK,
            REF.LOCK,
            Path(REF.math.__file__),
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
            *(Path(m["path"]) / "tokenizer.json" for m in models.values()),
        }
    )
    rules = {
        "pins": {str(p): sha(p) for p in sorted(paths)},
        "models": models,
        "cases": rows,
        "neutral_text": NEUTRAL,
        "neutral_prefix_ids": neutral,
        "donor_prefix_tokens": N,
        "original_donor_min_length": 128,
        "cap": 2048,
        "batch": 8,
        "stops": parent["stops"],
        "seed": SEED,
        "eligibility": "The complete fixed donor must naturally emit an explicit exact rational answer then EOS, with at least 128 non-stop tokens. Only its first 64 observed token IDs can be given. Reject if these mention a final-answer/proof-completion marker or if any atom/scalar/fraction is the exact gold value. Do not use IF outcome to select cases.",
        "cue_controls": "Other context is the fixed neutral 64-token prose; additionally match a different eligible donor's 64 native token prefix by level then subject then frozen salted ID, rejecting any cue containing target gold or final markers. No gold or any completed answer is passed into either branch.",
        "native": "Run natural full IF and natural fixed source with stock layered-RoPE BF16. Rerun IF same prompts and fixed slots. Force only the agreed first 64 actions, each with the original cached advance, then release all choices. Cap includes the supplied 64. Strict primary is exact explicitly declared answer in the truly free tail and real EOS. Report all natural cases and eligible denominator, total EOS, complete answers and resumed traces. No weight change or deployable equal-parameter claim.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, rules)
    return parent, rules


def prohibited(text, gold):
    if (
        REF.math.DECLARATION.search(text)
        or TERMINAL.search(text)
        or re.search(r"\b(?:proof complete|as required|which proves the claim)\b", text, re.IGNORECASE)
    ):
        return "final-answer or proof-completion marker"
    values = [
        m.group()
        for pattern in (REF.math.TEX_FRACTION, REF.math.FRACTION, PLAIN_NUMBER)
        for m in pattern.finditer(text)
    ]
    if any(REF.math.rational(x) == gold for x in values):
        return "literal exact-gold scalar or fraction"
    return None


def read_raw(role):
    path = WORK / f"{role}.json"
    data = read(path)
    verify(LOCK, data["protocol_sha256"])
    return data


def lock_replay(rules, tok):
    fixed = read_raw("fixed_masked")
    source = prior.case_map(fixed["rows"])
    cases = prior.case_map(rules["cases"])
    eligible, excluded = {}, {}
    for i, q in cases.items():
        r = source[i]
        prefix = r["tokens"][: rules["donor_prefix_tokens"]]
        if not r["strict_eos"] or len(r["tokens"]) < rules["original_donor_min_length"]:
            excluded[i] = "donor incorrect, capped, or too short"
            continue
        reason = prohibited(tok.decode(prefix, skip_special_tokens=False), Fraction(q["gold"]))
        if reason or any(j in rules["stops"] for j in prefix):
            excluded[i] = reason or "explicit stop in supplied prefix"
            continue
        eligible[i] = prefix
    rows = {}
    for i, pre in eligible.items():
        q = cases[i]
        alternatives = sorted(
            (j for j in eligible if j != i),
            key=lambda j: (
                abs(cases[j]["level"] - q["level"]),
                j.split("/")[0] != i.split("/")[0],
                priority(i, j),
            ),
        )
        yoke = next(
            (
                j
                for j in alternatives
                if not prohibited(tok.decode(eligible[j], skip_special_tokens=False), Fraction(q["gold"]))
            ),
            None,
        )
        rows[i] = {
            "informative_ids": pre,
            "informative_text": tok.decode(pre, skip_special_tokens=False),
            "original_teacher_length": len(source[i]["tokens"]),
            "yoked_case": yoke,
            "yoked_ids": eligible[yoke] if yoke else None,
        }
    doc = {
        "protocol_sha256": sha(LOCK),
        "source_fixed_raw_sha256": sha(WORK / "fixed_masked.json"),
        "rows": rows,
        "excluded": excluded,
    }
    if REPLAY.exists() and read(REPLAY) != doc:
        raise ValueError("The donor-only, frozen replay selection changed")
    if not REPLAY.exists():
        write_json(REPLAY, doc)
    print(
        "native donor cue selection",
        len(rows),
        "of",
        len(cases),
        "exclusions",
        Counter(excluded.values()),
        flush=True,
    )
    return doc


@torch.inference_mode()
def native(parent, rules, role, arm, model, tok, changes=None):
    path = WORK / f"{arm}.json"
    if sum(q.numel() for q in model.parameters()) != parent["parameters"]:
        raise ValueError("Physical source parameters changed since the registered donor and IF receipts")
    if path.exists():
        data = read_raw(arm)
        if data["model"] != rules["models"][role] or data["replay_protocol_sha256"] != (
            sha(REPLAY) if changes is not None else None
        ):
            raise ValueError("Incompatible recorded arm")
        return
    cases = rules["cases"]
    width = ((max(len(r["input_ids"]) for r in cases) + rules["cap"] + 127) // 128) * 128
    results = []
    with decoder_layer_rope():
        dec = Decoder(model, batch=rules["batch"], context=width)
        canary = REF.merge.native_probe(dec, parent["smoke"], role)
        for start in range(0, len(cases), rules["batch"]):
            items = cases[start : start + rules["batch"]]
            queue = [(r, r["input_ids"], rules["cap"]) for r in items]
            initial = [len(seq) for _, seq, _ in queue]
            chosen = [(changes or {}).get(q["id"], []) for q in items]
            if changes is not None:
                native_prefill, native_step = dec.prefill, dec.step

                def prefill(seq, slots, raw=native_prefill, forced=chosen, items_proc=queue):
                    if list(slots) != list(range(len(items_proc))) or any(
                        x != y[1] for x, y in zip(seq, items_proc, strict=True)
                    ):
                        raise ValueError("Matched native prompt or cache slots changed")
                    out = raw(seq, slots)
                    for i, q in enumerate(forced):
                        if q:
                            out[i, q[0]] = torch.inf
                    return out

                def step(ids, positions, raw=native_step, force=chosen, lengths=initial):
                    predicted = raw(ids, positions)
                    for i, q in enumerate(force):
                        j = positions[i] - lengths[i] + 1
                        if 0 < j < len(q):
                            predicted[i] = q[j]
                    return predicted

                dec.prefill, dec.step = prefill, step
            witness = REF.WitnessTokenizer(tok)
            try:
                for r, text, n, end in dec.generate(queue, rules["stops"], witness, lambda *_: False):
                    actual = list(witness.ids)
                    forced = (changes or {}).get(r["id"], [])
                    k = len(forced)
                    if (
                        len(actual) != n
                        or actual[:k] != forced
                        or tok.decode(actual, skip_special_tokens=False) != text
                    ):
                        raise ValueError(
                            "The actual cache replay did not contain the registered supplied prefix"
                        )
                    free = actual[k:]
                    free_text = tok.decode(free, skip_special_tokens=False)
                    value = REF.math.final_rational(free_text)
                    whole = REF.math.final_rational(text)
                    correct = value is not None and value == Fraction(r["gold"])
                    results.append(
                        {
                            "id": r["id"],
                            "tokens": actual,
                            "text": text,
                            "finish": end,
                            "forced_count": k,
                            "free_tokens": free,
                            "free_text": free_text,
                            "first_free": tok.decode(free[:1], skip_special_tokens=False),
                            "strict_eos": correct and end == "eos",
                            "correct_numeric": correct,
                            "explicit_free_answer": str(value) if value is not None else None,
                            "explicit_combined_answer": str(whole) if whole is not None else None,
                            "free_arithmetic_marker": bool(reason.CALC.search(free_text)),
                            "free_prefinal_tokens": reason.marks(free_text, tok)["prefinal_tokens_reencoded"],
                        }
                    )
            finally:
                if changes is not None:
                    del dec.prefill, dec.step
            print("native", arm, len(results), "of", len(cases), flush=True)
    if Counter(q["id"] for q in results) != Counter(r["id"] for r in cases):
        raise ValueError("A matched response row is absent or repeated")
    doc = {
        "protocol_sha256": sha(LOCK),
        "model": rules["models"][role],
        "canary": canary,
        "rows": results,
        "replay_protocol_sha256": sha(REPLAY) if changes is not None else None,
    }
    write_json(path, doc)


def summarize(rules, replay):
    arms = ("if_teacher", "fixed_masked", "informative", "neutral", "yoked")
    raw = {arm: read_raw(arm) for arm in arms}
    rows = {arm: prior.case_map(q["rows"]) for arm, q in raw.items()}
    selected = list(replay["rows"])
    matched_yoked = [i for i, q in replay["rows"].items() if q["yoked_ids"] is not None]
    for arm in ("informative", "neutral", "yoked"):
        missing = set(rows[arm]) - set(matched_yoked if arm == "yoked" else selected)
        if any(
            rows[arm][i]["tokens"] != rows["if_teacher"][i]["tokens"]
            or rows[arm][i]["finish"] != rows["if_teacher"][i]["finish"]
            for i in missing
        ):
            raise ValueError("A non-intervened companion native trace changed")
    banks = {}
    for key, ids in (
        ("all", list(rows["if_teacher"])),
        ("donor_eligible", selected),
        ("yoked_eligible", matched_yoked),
    ):
        banks[key] = {}
        for arm in arms[:2] if key == "all" else arms[:-1] if key == "donor_eligible" else arms:
            q = [rows[arm][i] for i in ids]
            banks[key][arm] = {
                "n": len(q),
                "strict_eos": sum(r["strict_eos"] for r in q),
                "numeric": sum(r["correct_numeric"] for r in q),
                "eos": sum(r["finish"] == "eos" for r in q),
                "free_arithmetic_markers": sum(r["free_arithmetic_marker"] for r in q),
                "free_prefinal_24plus": sum(r["free_prefinal_tokens"] >= 24 for r in q),
                "free_length_median": float(np.median([len(r["free_tokens"]) for r in q])) if q else None,
                "immediate_eos_after_cue": sum(not r["free_tokens"] and r["finish"] == "eos" for r in q),
            }
    rng = np.random.default_rng(SEED)
    pairs = {}
    for name, ids in (("if_teacher", selected), ("neutral", selected), ("yoked", matched_yoked)):
        if not ids:
            continue
        delta = np.array(
            [int(rows["informative"][i]["strict_eos"]) - int(rows[name][i]["strict_eos"]) for i in ids]
        )
        draws = rng.integers(len(ids), size=(10000, len(ids)))
        pairs[name] = {
            "pp": float(100 * delta.mean()),
            "ci95_pp": np.quantile(100 * delta[draws].mean(axis=1), (0.025, 0.975)).tolist(),
            "gains": [i for i, x in zip(ids, delta, strict=True) if x > 0],
            "losses": [i for i, x in zip(ids, delta, strict=True) if x < 0],
        }
    result = {
        "protocol_sha256": sha(LOCK),
        "replay_protocol_sha256": sha(REPLAY),
        "counts": banks,
        "informative_paired": pairs,
        "native_raw_sha256": {r: sha(WORK / f"{r}.json") for r in arms},
    }
    write_json(REPORT / "results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    args = parser.parse_args()
    p, r = freeze()
    print("native 64-step restart freeze", sha(LOCK), flush=True)
    if args.stage == "run":
        with prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(4)
            torch.cuda.set_device(prior.GPU)
            donor = r["models"]["fixed_masked"]
            selection.old.verify_weights(donor)
            donor_tok = Tokenizer.from_file(str(Path(donor["path"]) / "tokenizer.json"))
            source = prior.load_model(Path(donor["path"]), prior.GPU)
            native(p, r, "fixed_masked", "fixed_masked", source, donor_tok)
            del source
            gc.collect()
            torch.cuda.empty_cache()
            anchor = r["models"]["if_teacher"]
            selection.old.verify_weights(anchor)
            tok = Tokenizer.from_file(str(Path(anchor["path"]) / "tokenizer.json"))
            replay = lock_replay(r, tok)
            model = prior.load_model(Path(anchor["path"]), prior.GPU)
            native(p, r, "if_teacher", "if_teacher", model, tok)
            for key, d in (
                ("informative", {i: q["informative_ids"] for i, q in replay["rows"].items()}),
                ("neutral", {i: r["neutral_prefix_ids"] for i in replay["rows"]}),
                (
                    "yoked",
                    {i: q["yoked_ids"] for i, q in replay["rows"].items() if q["yoked_ids"] is not None},
                ),
            ):
                native(p, r, "if_teacher", key, model, tok, d)
        summarize(r, replay)
    elif args.stage == "report":
        summarize(r, read(REPLAY))
