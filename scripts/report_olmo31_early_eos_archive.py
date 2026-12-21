"""Recompute EOS and answer-stage diagnostics on registered paired trajectories."""

import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from scripts import eval_olmo31_fusion_hard_math as rational
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_natural_finalization import events

R = Path("reports/delta_geometry")
B = R / "olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar"
T = Path("/tmp/dry_disutil_20261218")
RES = Path("results/ifeval_fusion")
OUT_DIR = B / "premature_rate_train/hazard_archive"
OUT = OUT_DIR / "scores.json"
CUTOFF = 32
DIRECT = re.compile(r"\A\s*(?:\*\*)?(?:answer|final\s+answer)\s*[:=]", re.IGNORECASE)
TAKEN = {}


def load(path):
    data = (
        json.loads(path.read_text())
        if path.suffix != ".jsonl"
        else [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    )
    TAKEN[str(path)] = sha(path)
    return data


def pinned(path, plan, field="protocol_sha256"):
    x = load(path)
    verify(plan, x[field])
    TAKEN[str(plan)] = x[field]
    return x


def arms(root, mapping, digests):
    result = {}
    for role, key, name in mapping:
        path = root / name
        verify(path, digests[key])
        rows = load(path)
        if isinstance(rows, dict):
            rows = rows["rows"]
        if len(rows) != len({r["id"] for r in rows}):
            raise ValueError(f"Nonunique ID in {path}")
        result[role] = rows
    return result


def numbers(cases):
    result = {}
    for c in cases:
        gold = str(c.get("gold", c.get("answer"))).replace(",", "").lstrip("$").strip()
        result[c["id"]] = Fraction(gold)
    if len(result) != len(cases):
        raise ValueError("Nonunique case inventory")
    return result


def suites():
    older = B / "older_math_teacher_train"
    seed = load(R / "code31_intermediate_repair_lock.json")
    short_old = pinned(older / "scores.json", older / "protocol.json")
    orig_gsm = numbers([c["row"] for c in seed["cohort"]["pool"]])
    short_arms = arms(
        RES / "code31_intermediate_repair",
        [
            ("code31", "code31", "discovery_olmo-code31.json"),
            ("math31_conditional", "math31_archive", "discovery_olmo-math31.json"),
        ],
        short_old["raw_sha256"],
    ) | arms(
        T / "olmo31_older_math_teacher_train",
        [("old_math", "old_math", "old_math.json")],
        short_old["raw_sha256"],
    )
    yield (
        "gsm_prior_author_train",
        "512, original Answer prompt; Math3.1 purposely conditions on Code noncomplete",
        orig_gsm,
        short_arms,
    )
    old_long = older / "long_cap"
    long_gold = numbers([c["row"] for c in load(old_long / "protocol.json")["cases"]])
    yield (
        "gsm_prior_author_train_long",
        "1536, fixed 24 of previous pool; do not pool with 512",
        long_gold,
        arms(
            T / "olmo31_older_math_teacher_train/long_cap",
            [(r, r, f"{r}.json") for r in ("code31", "old_math")],
            pinned(old_long / "scores.json", old_long / "protocol.json")["raw_sha256"],
        ),
    )

    rate = B / "premature_rate_train"
    history = B / "branch_transport/native_fork_down_bands/common_history_merge"
    raw_history = T / "olmo31_fusion_branch_transport/last_ffn_native_states/common_history_merge"
    probe = history / "early_answer_rate_probe"
    source_rate = pinned(rate / "scores.json", rate / "protocol.json")
    rated = pinned(probe / "scores.json", probe / "protocol.json")
    if any(source_rate["raw_sha256"][r] != rated["raw_sha256"][r] for r in ("code31", "math31")):
        raise ValueError("The rate probe teacher hashes changed")
    yield (
        "gsm_author_train_net_rate",
        "1024, structural net-then-multiply; same Answer prompt",
        numbers(load(rate / "protocol.json")["cases"]),
        (
            arms(
                T / "olmo31_premature_rate_train",
                [(r, r, f"{r}.json") for r in ("code31", "math31")],
                rated["raw_sha256"],
            )
            | arms(
                raw_history / "early_answer_rate_probe",
                [("fixed", "fusion", "fusion.json")],
                rated["raw_sha256"],
            )
        ),
    )
    main = pinned(history / "scores.json", history / "evaluation_protocol.json")
    p = load(history / "evaluation_protocol.json")
    mapping = [("code31", "code"), ("math31", "math"), ("fixed", "fusion")]
    for domain in ("math", "code"):
        cases = p["test"][domain]
        refs = {key: entry[domain] for key, entry in main["artifact_sha256"].items()}
        yield (
            f"author_primary168_{domain}",
            "512 GSM8K Answer or 384 APPS callable prompts; prior construction-disjoint",
            (numbers(cases) if domain == "math" else {c["id"]: None for c in cases}),
            arms(raw_history, [(u, v, f"independent_{domain}_{v}.json") for u, v in mapping], refs),
        )

    formal_lock = B / "formal_protocol.json"
    formal = load(formal_lock)
    formal_scores = pinned(B / "scores.json", formal_lock)
    paths = [(r, r, formal["archive"][r]["path"]) for r in ("code31", "math31")]
    for r, _, _ in paths:
        if formal_scores["raw_sha256"][r] != formal["archive"][r]["sha256"]:
            raise ValueError("Formal archive receipt is inconsistent")
    raw_formal = arms(
        Path("."),
        paths
        + [
            (
                "fixed",
                "fixed_masked",
                str(RES / "olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/fixed_masked.json"),
            )
        ],
        formal_scores["raw_sha256"],
    )
    for role, a in raw_formal.items():
        if {(r["id"], r["task"]) for r in a} != {
            (id_, task) for task, ids in formal["expected_ids"].items() for id_ in ids
        }:
            raise ValueError(f"Formal task/prompt IDs differ for {role}")
    expected = numbers(load(Path("data/diagnostics/gsm8k.jsonl")))
    if expected.keys() != set(formal["expected_ids"]["gsm8k"]):
        raise ValueError("Official GSM8K gold inventory does not match frozen prompt list")
    yield (
        "formal_gsm8k_test",
        "512 original formal Answer, read-only evaluation",
        expected,
        {r: [x for x in a if x["task"] == "gsm8k"] for r, a in raw_formal.items()},
    )
    yield (
        "formal_humaneval_test",
        "384 official formal function completion, read-only evaluation",
        {uid: None for uid in formal["expected_ids"]["humaneval"]},
        {r: [x for x in a if x["task"] == "humaneval"] for r, a in raw_formal.items()},
    )

    scout = B / "rational_branch_scout"
    yield (
        "math_rational_author_train",
        "1536, algebra and number theory, ordinary prompt",
        numbers(load(scout / "protocol.json")["cases"]),
        arms(
            T / "olmo31_rational_branch_scout",
            [("math31", "math31", "math31.json"), ("fixed", "fixed_masked", "fixed_masked.json")],
            pinned(scout / "scores.json", scout / "protocol.json")["raw_sha256"],
        ),
    )

    standard = B / "standardized_math_teachers"
    receipt = pinned(standard / "fixed_fusion/scores.json", standard / "fixed_fusion/protocol.json")
    yield (
        "math_standardized_author_train",
        "1536, three other subjects, structured Final answer format",
        numbers(load(standard / "protocol.json")["cases"]),
        (
            arms(
                T / "olmo31_standardized_math_teachers",
                [(r, r, f"{r}.json") for r in ("code31", "math31")],
                receipt["raw_sha256"],
            )
            | arms(
                T / "olmo31_standardized_math_teachers/fixed_fusion",
                [("fixed", "fixed_masked", "fixed_masked.json")],
                receipt["raw_sha256"],
            )
        ),
    )

    hard = B / "hard_math_holdout"
    receipt = pinned(hard / "scores.json", hard / "protocol.json")
    yield (
        "math_hard_test",
        "2048 official MATH 4–5 rational holdout, read-only evaluation",
        numbers(load(hard / "protocol.json")["cohort"]),
        arms(
            RES / "olmo31_fixed_scalar_hard_math",
            [
                ("code31", "code31", "code31.json"),
                ("math31", "math31", "math31.json"),
                ("fixed", "fixed_masked", "fixed_masked.json"),
            ],
            receipt["raw_sha256"],
        ),
    )
    ext = B / "independent_domains"
    receipt = pinned(ext / "scores.json", ext / "protocol.json")
    cohort = [r["row"] for r in load(ext / "protocol.json")["cohorts"]["math"]]
    yield (
        "math500_scalar_fixed_fusion_test",
        "1536 official MATH-500 scalar subset, read-only evaluation",
        numbers(cohort),
        arms(
            RES / "olmo31_fixed_scalar_independent_domains",
            [
                ("code31", "code31", "code31_math.json"),
                ("math31", "math31", "math31_math.json"),
                ("fixed", "fixed_masked", "fixed_masked_math.json"),
            ],
            {role: domains["math"] for role, domains in receipt["raw_sha256"].items()},
        ),
    )
    prior_math500 = R / "math500_teacher_complementarity"
    paired_math500 = pinned(prior_math500 / "scores.json", prior_math500 / "plan.json", "plan_sha256")
    yield (
        "math500_teacher_pair_test",
        "1536 original MATH-500 matched numeric teacher study, read-only evaluation",
        numbers([r["row"] for r in load(prior_math500 / "plan.json")["cohort"]]),
        arms(
            RES / "math500_teacher_complementarity",
            [(role, role, f"trajectory_{role}.json") for role in ("code31", "math31")],
            {role: entry["sha256"] for role, entry in paired_math500["trajectory_sources"].items()},
        ),
    )


def token_count(r):
    x = r.get("total_new", r.get("generated", r.get("tokens")))
    return x if isinstance(x, int) else len(x)


def measure(rows, gold):
    eligible = {r["id"]: r for r in rows if r["id"] in gold}
    measured = {}
    for uid, r in eligible.items():
        n = token_count(r)
        true_eos = r["finish"] == "eos"
        early = true_eos and n < CUTOFF
        early_direct = early and bool(DIRECT.search(r["text"]))
        if gold[uid] is None:
            ok = bool(r["correct"])
            pred = None
            kind = "correct" if ok else "wrong"
            arithmetic = False
        else:
            pred = rational.final_rational(r["text"])
            ok = pred == gold[uid]
            kind = "unparsed" if pred is None else "correct" if ok else "wrong"
            arithmetic = r["finish"] == "length" and any(
                e["category"] == "verified_equation" for e in events(r["text"], str(gold[uid]))
            )
        measured[uid] = {
            "new_tokens": n,
            "finish": r["finish"],
            "early_eos": early,
            "early_direct": early_direct,
            "kind": kind,
            "strict": true_eos and ok,
            "fallback_correct": r.get("correct"),
            "capped_gold_equation": arithmetic,
            "answer": str(pred) if pred is not None else None,
        }
    return measured


def aggregate(rows):
    values = list(rows.values())
    return {
        "n": len(values),
        "finish": dict(Counter(r["finish"] for r in values)),
        "native_eos_and_exact": sum(r["strict"] for r in values),
        "early_eos": sum(r["early_eos"] for r in values),
        "early_eos_correct": sum(r["early_eos"] and r["kind"] == "correct" for r in values),
        "early_eos_wrong": sum(r["early_eos"] and r["kind"] == "wrong" for r in values),
        "early_eos_unparsed": sum(r["early_eos"] and r["kind"] == "unparsed" for r in values),
        "early_wrong_starts_answer": sum(r["early_direct"] and r["kind"] == "wrong" for r in values),
        "capped_gold_equation": sum(r["capped_gold_equation"] for r in values),
    }


def paired(a, b):
    common = a.keys() & b.keys()
    awake = [uid for uid in common if a[uid]["early_eos"] and a[uid]["kind"] == "wrong"]
    return {
        "matched_n": len(common),
        "reference_early_wrong_n": len(awake),
        "other_early_wrong": sum(b[uid]["early_eos"] and b[uid]["kind"] == "wrong" for uid in awake),
        "other_eos_explicit_correct": sum(b[uid]["strict"] for uid in awake),
        "other_got_numeric_result": sum(b[uid]["kind"] == "correct" for uid in awake),
        "other_length": sum(b[uid]["finish"] == "length" for uid in awake),
    }


def run():
    report = {}
    for suite, note, gold, raw in suites():
        per = {r: measure(a, gold) for r, a in raw.items()}
        for role, a in per.items():
            if role != "math31_conditional" and a.keys() != gold.keys():
                raise ValueError(f"Coverage mismatch for {suite}/{role}")
        pairs = {
            f"{a}->{b}": paired(per[a], per[b])
            for left, right in combinations(per, 2)
            for a, b in ((left, right), (right, left))
        }
        report[suite] = {
            "protocol_notes": note,
            "arm_counts": {k: aggregate(v) for k, v in per.items()},
            "pair_transitions": pairs,
            "early_rows": {k: {uid: r for uid, r in v.items() if r["early_eos"]} for k, v in per.items()},
        }
        print(suite, report[suite]["arm_counts"], flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(
        OUT,
        {
            "diagnostic_only": True,
            "early_definition": "true EOS after fewer than 32 emitted tokens",
            "sources": TAKEN,
            "suites": report,
        },
    )
    print("early termination archive sealed", sha(OUT), len(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.parse_args()
    run()
