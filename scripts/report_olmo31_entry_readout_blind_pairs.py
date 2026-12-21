"""Describe preregistered entry-readout blind results without changing any evaluator."""

from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo31_gsm_train_blind128 as blind
from scripts.ifeval_run import sha, verify, write_json

REPORT = blind.rate.REPORT / "shared_answer_readout/entry_vs_eos/physical"
OUT = REPORT / "blind128_pairs.json"
ROLES = ("code31", "math31", "fixed_masked", "candidate", "mean_control")
ANSWER, OKAY = 16533, 33413
CUTOFF = 32
BASELINE = "code31"
TREATMENTS = ("candidate", "mean_control")
METRICS = ("exact", "strict", "original", "early_wrong", "early_correct")


def first(row):
    return row["tokens"][0] if row["tokens"] else None


def early_correct(row):
    return row["strict"] and len(row["tokens"]) < CUTOFF


def score(row, key):
    if key == "original":
        return bool(row["original_score"]["correct"])
    if key == "early_wrong":
        return row["premature_wrong"]
    if key == "early_correct":
        return early_correct(row)
    return row[key]


def effect(a, b, ids, key, rng):
    av = np.asarray([score(a[uid], key) for uid in ids], dtype=np.int8)
    bv = np.asarray([score(b[uid], key) for uid in ids], dtype=np.int8)
    diff = av - bv
    take = rng.integers(len(ids), size=(10_000, len(ids)))
    return {
        "candidate": int(av.sum()),
        "mean_control": int(bv.sum()),
        "difference_pp": float(diff.mean() * 100),
        "wins": [uid for uid, d in zip(ids, diff, strict=True) if d > 0],
        "losses": [uid for uid, d in zip(ids, diff, strict=True) if d < 0],
        "paired95_pp": np.quantile(diff[take].mean(1) * 100, (0.025, 0.975)).tolist(),
    }


def first_difference(a, b):
    left, right = a["tokens"], b["tokens"]
    common = min(len(left), len(right))
    k = next((i for i in range(common) if left[i] != right[i]), None)
    return k if k is not None else (None if len(left) == len(right) else common)


def rank_group(ids, code, raw):
    out = {}
    for role in TREATMENTS:
        arm = raw[role]
        wins = [uid for uid in ids if arm[uid]["strict"] and not code[uid]["strict"]]
        losses = [uid for uid in ids if code[uid]["strict"] and not arm[uid]["strict"]]
        changed = [uid for uid in ids if first(code[uid]) != first(arm[uid])]
        seq_changed = [
            uid
            for uid in ids
            if first_difference(code[uid], arm[uid]) is not None or code[uid]["finish"] != arm[uid]["finish"]
        ]
        out[role] = {
            "strict": sum(arm[uid]["strict"] for uid in ids),
            "early_wrong": sum(arm[uid]["premature_wrong"] for uid in ids),
            "early_correct": sum(early_correct(arm[uid]) for uid in ids),
            "first_changed": changed,
            "answer_to_okay": [
                uid for uid in changed if first(code[uid]) == ANSWER and first(arm[uid]) == OKAY
            ],
            "complete_trace_changed": seq_changed,
            "strict_wins": wins,
            "strict_losses": losses,
            "strict_wins_with_first_change": [uid for uid in wins if uid in changed],
            "strict_losses_with_first_change": [uid for uid in losses if uid in changed],
        }
    return {"n": len(ids), "baseline_strict": sum(code[uid]["strict"] for uid in ids), "arms": out}


def row_view(row, reference):
    return {
        "first_token_id": first(row),
        "first_diff_from_code31": first_difference(reference, row),
        "exact": row["exact"],
        "strict": row["strict"],
        "early_wrong": row["premature_wrong"],
        "early_correct": early_correct(row),
        "answer": row["answer"],
        "finish": row["finish"],
        "emitted": len(row["tokens"]),
    }


def run():
    p, registered = blind.registry()
    original = blind.read(blind.OUT)
    verify(blind.LOCK, original["protocol_sha256"])
    verify(blind.MODELS, original["model_registry_sha256"])
    if set(registered["models"]) != set(ROLES):
        raise ValueError("Expected precisely the five pre-registered roles")
    cases = {c["id"]: c for c in p["cases"]}
    ids = list(cases)
    raw = {}
    tokens = {}
    for role, m in registered["models"].items():
        path = blind.WORK / f"{role}.json"
        verify(path, original["raw_sha256"][role])
        body = blind.read(path)
        verify(blind.LOCK, body["protocol_sha256"])
        verify(blind.MODELS, body["model_registry_sha256"])
        if (
            body["model"] != m
            or body["role"] != role
            or not all(body["preflight"]["top1"])
            or Counter(r["id"] for r in body["rows"]) != Counter(ids)
        ):
            raise ValueError(f"Unverifiable frozen archive for {role}")
        tok = Tokenizer.from_file(str(Path(m["path"]) / "tokenizer.json"))
        ordinary = {r["id"]: r for r in body["rows"]}
        for uid, r in ordinary.items():
            fresh = blind.rate.score(cases[uid], tok, r["tokens"], r["finish"])
            fresh["original_score"] = blind.archived_score(cases[uid], fresh["text"])
            if fresh != r:
                raise ValueError("Independent raw score or token decode mismatch")
        raw[role] = ordinary
        tokens[role] = int(sum(len(r["tokens"]) for r in body["rows"]))
    code = raw[BASELINE]
    group = {
        "starts_answer": [i for i, r in code.items() if first(r) == ANSWER],
        "early_wrong": [i for i, r in code.items() if r["premature_wrong"]],
        "early_correct": [i for i, r in code.items() if early_correct(r)],
        "other_first": [i for i, r in code.items() if first(r) != ANSWER],
    }
    breakout = {k: rank_group(c, code, raw) for k, c in group.items()}
    traced = set(group["starts_answer"])
    for g in breakout.values():
        for a in g["arms"].values():
            traced.update(a["first_changed"] + a["strict_wins"] + a["strict_losses"])
    pair = {
        k: effect(raw["candidate"], raw["mean_control"], ids, k, np.random.default_rng(20261219))
        for k in METRICS
    }
    original_sha = sha(blind.OUT)
    output = {
        "protocol_sha256": sha(blind.LOCK),
        "checkpoint_registry_sha256": sha(blind.MODELS),
        "original_score_sha256": original_sha,
        "raw_sha256": original["raw_sha256"],
        "summarized_arms": {
            role: {key: sum(score(r, key) for r in a.values()) for key in METRICS} for role, a in raw.items()
        },
        "emitted_tokens": tokens,
        "same_dose_candidate_vs_mean": pair,
        "code31_groups": breakout,
        "case_changes": {
            uid: {r: row_view(raw[r][uid], code[uid]) for r in ROLES} for uid in ids if uid in traced
        },
        "scope": "Independent evaluation audit. First-token association does not isolate all possible later readout effects. "
        "Existing checkpoints and scorer left unchanged; results never selected any candidate.",
    }
    write_json(OUT, output)
    print(
        "blind five-arm causal stratification",
        sha(OUT),
        "original",
        original_sha,
        "pair",
        pair,
        "full decoded archives validated",
        sum(len(x) for x in raw.values()),
        flush=True,
    )


if __name__ == "__main__":
    run()
