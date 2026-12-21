"""Verify native arithmetic tapes and describe the completed archive-only shard pair."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from scripts import audit_olmo3_graft_native_arithmetic_pivots as pilot
from scripts.ifeval_run import sha, verify, write_json


COMPANION = pilot.REPORT / "gpu2_shard_registration.json"
COMPANION_OUT = pilot.REPORT / "gpu2_shard.json"
OUTPUT = pilot.REPORT / "paired_device_summary.json"


def companion_plan(original):
    companion = pilot.READ(COMPANION)
    for path, digest in companion["pins"].items():
        verify(Path(path), digest)
    verify(pilot.LOCK, companion["source_protocol_sha256"])
    positions = companion["source_question_positions_zero_based"]
    if positions != list(range(12, len(original["cases"]))) or companion["gpu"] != 2:
        raise ValueError("Unexpected companion device or archive positions")
    if companion["cases"] != [original["cases"][index] for index in positions]:
        raise ValueError("Companion cases or prompt IDs changed")
    common_fields = ("cap", "stops", "early_cap", "max_offset", "max_forced_tokens", "role", "parameters", "selection")
    if any(companion[key] != original[key] for key in common_fields):
        raise ValueError("The companion changed the locked measurement")
    return companion


def run_companion(original):
    plan = companion_plan(original)
    pilot.LOCK = COMPANION
    pilot.OUT = COMPANION_OUT
    pilot.WORK = pilot.WORK / "gpu2_shard"
    pilot.WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    pilot.run(plan)


def checked_score(tok, case, result, stops, cap):
    tokens = pilot.all_tokens(result)
    rescored = pilot.TRIAL.score(tok, case, tokens)
    if rescored != result or len(tokens) > cap or (result["terminal"] is None and len(tokens) != cap):
        raise ValueError(f"Raw generation or stop cannot be reconstructed for {case['id']}")
    if result["terminal"] is not None and result["terminal"] not in stops:
        raise ValueError(f"Unknown EOS for {case['id']}")
    return tokens


def valid_foil(tok, fork):
    opt = fork["option"]
    rendered = tok.decode(opt["foil"], skip_special_tokens=False)
    exact = opt["teacher_relation"]
    if opt["kind"] == "c":
        return pilot.PROOF.number(rendered) != Fraction(exact["c"])
    operator = pilot.PROOF.ALIASES.get(rendered, rendered)
    a, b = (Fraction(exact[k]) for k in ("a", "b"))
    try:
        return pilot.PROOF.OPS[operator](a, b) != Fraction(exact["c"])
    except ZeroDivisionError:
        return True


def verified_overlap(tok, case, source_tokens, recipient_tokens, early_cap):
    def equations(tokens):
        text = tok.decode(tokens, skip_special_tokens=False)
        rows = {}
        for row in pilot.operations(text, require_true=True):
            key = (row["a"], row["op"], row["b"], row["c"])
            rows.setdefault(key, row["c_span"][1])
        return text, rows

    intermediates = {
        (r["a"], r["op"], r["b"], r["c"])
        for r in pilot.source_rows(tok, source_tokens, case["gold"])
    }
    _, source = equations(source_tokens)
    teacher_final = {eq for eq in source if eq[-1] == case["gold"]}
    result = {}
    for cap in (early_cap, 1024):
        prefix = recipient_tokens[:cap]
        text, present = equations(prefix)
        shared_gold = sorted(teacher_final.intersection(present))
        first_witness = None
        if shared_gold:
            end = min(present[eq] for eq in shared_gold)
            expected = text[:end]
            first_witness = next(
                count for count in range(1, len(prefix) + 1)
                if tok.decode(prefix[:count], skip_special_tokens=False).startswith(expected)
            )
        result[str(cap)] = {
            "shared_verified_intermediates": sorted(intermediates.intersection(present)),
            "shared_verified_gold_equations": shared_gold,
            "first_shared_gold_equation_end_token": first_witness,
        }
    return result


def summarize_rows(tok, plan, rows, sources):
    for case, row in zip(plan["cases"], rows, strict=True):
        if case["id"] != row["id"]:
            raise ValueError("Case order changed")
        full = checked_score(tok, case, row["native"], plan["stops"], plan["cap"])
        short = checked_score(tok, case, row["native_384"], plan["stops"], plan["early_cap"])
        if short != full[:plan["early_cap"]]:
            raise ValueError("The short result is not the exact native long-trajectory prefix")
        match_counts, forks = row["match_counts"], row["forks"]
        parameters = {"id": row["id"], "gpu": plan["gpu"], "risk_tier": row["risk_tier"],
                      "matched_candidates": match_counts, "native_1024": pilot.brief(row["native"]),
                      "native_384": pilot.brief(row["native_384"]), "forks": [],
                      "shared_verified_calculations": verified_overlap(
                          tok, case, sources[case["id"]], row["native"]["tokens"], plan["early_cap"])}
        for fork in forks:
            opt = fork["option"]
            pos = opt["offset"]
            dose = len(opt["teacher"])
            if len({tuple(opt[k]) for k in ("native", "teacher", "foil")}) != 3 or not 0 < pos < plan["max_offset"]:
                raise ValueError("Branch timing or distinctness changed")
            competitors = {"offset": pos, "kind": opt["kind"], "dose": dose, "tokens": {}, "outcomes": {}}
            for key, arm in fork["arms"].items():
                actual = checked_score(tok, case, arm["result"], plan["stops"], plan["cap"])
                if (len(opt[key]) != dose or actual[:pos] != full[:pos] or actual[pos:pos + dose] != opt[key]
                        or len(arm["actions"]) != dose or set(actual[pos:pos + dose]) & set(plan["stops"])):
                    raise ValueError("Clone prefix, dose, or stop field changed")
                competitors["tokens"][key] = actual
                competitors["outcomes"][key] = pilot.brief(arm["result"])
            exact = competitors["tokens"]["native"] == full and all(
                a["token"] == a["native"] for a in fork["arms"]["native"]["actions"])
            strict = exact and not row["native"]["strict"] and competitors["outcomes"]["teacher"]["strict"] and not (
                competitors["outcomes"]["foil"]["strict"])
            parameters["forks"].append({"offset": pos, "kind": opt["kind"], "dose": dose, "native_exact": exact,
                                        "foil_mathematically_wrong": valid_foil(tok, fork),
                                        "teacher_only_strict": strict and valid_foil(tok, fork),
                                        "outcomes": competitors["outcomes"]})
        yield parameters


def seal_first_shard(original):
    venue = pilot.WORK / "gpu3_12_sealed.json"
    if venue.exists():
        return venue
    complete = pilot.WORK / "trajectories.json"
    source = complete if complete.exists() else pilot.WORK / "partial.json"
    raw = pilot.READ(source)
    verify(pilot.LOCK, raw["protocol_sha256"])
    if len(raw["rows"]) < 12:
        raise ValueError("GPU3 still owes at least one of its 12 original native trajectories")
    fixed = original["cases"][:12]
    rows = raw["rows"][:12]
    if [row["id"] for row in rows] != [case["id"] for case in fixed]:
        raise ValueError("The first shard is not the fixed protocol prefix")
    write_json(venue, {"protocol_sha256": raw["protocol_sha256"], "source": str(source), "rows": rows})
    return venue


def combine(original):
    if OUTPUT.exists():
        raise ValueError("The paired result is already immutable")
    companion = companion_plan(original)
    first = seal_first_shard(original)
    second = pilot.WORK / "gpu2_shard" / "trajectories.json"
    companion_receipt = pilot.READ(COMPANION_OUT)
    verify(second, companion_receipt["raw_sha256"])
    verify(COMPANION, companion_receipt["protocol_sha256"])
    first_raw, second_raw = pilot.READ(first), pilot.READ(second)
    verify(pilot.LOCK, first_raw["protocol_sha256"])
    verify(COMPANION, second_raw["protocol_sha256"])
    spec = pilot.READ(pilot.graft.MODEL)
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    sources = {r["id"]: r["tokens"] for r in pilot.READ(pilot.SOURCE)["rows"]}
    rows = list(summarize_rows(tok, original | {"cases": original["cases"][:12]}, first_raw["rows"], sources))
    rows.extend(summarize_rows(tok, companion, second_raw["rows"], sources))
    wins = [r["id"] for r in rows if any(f["teacher_only_strict"] for f in r["forks"])]
    result = {"pins": {str(p): sha(p) for p in (Path(__file__), pilot.LOCK, COMPANION, COMPANION_OUT, first, second)},
              "scope": "Native measurement within each case. Device scheduling was amended for the last eight "
                       "fixed cases before observing them. The cohort is an exposed author-train development sample.",
              "cases": len(rows), "gpu_case_counts": dict(Counter(r["gpu"] for r in rows)),
              "parameters": original["parameters"], "strict_teacher_source": len(rows),
              "native_status": {str(cap): dict(Counter(r[f"native_{cap}"]["status"] for r in rows))
                                for cap in (384,1024)},
              "native_cost": {str(cap): {"total": sum(r[f"native_{cap}"]["tokens"] for r in rows),
                                         "median": median(r[f"native_{cap}"]["tokens"] for r in rows)}
                              for cap in (384, 1024)},
              "no_eos_at_384_then_strict": [r["id"] for r in rows if r["native_1024"]["strict"] and r["native_384"]["terminal"] is None],
              "same_verified_calculation_on_native_failures": {
                  str(cap): {key: [r["id"] for r in rows if not r[f"native_{cap}"]["strict"]
                                  and r["shared_verified_calculations"][str(cap)][key]]
                             for key in ("shared_verified_intermediates", "shared_verified_gold_equations")}
                  for cap in (384, 1024)},
              "match_counts": dict(sum((Counter(r["matched_candidates"]) for r in rows), Counter())),
              "forks": sum(len(r["forks"]) for r in rows), "teacher_only_strict": wins,
              "physical_gate_passed": len(wins) >= original["required_distinct_teacher_only_strict"],
              "fixed_56_opened": False, "fixed_48_32_opened": False, "rows": rows}
    write_json(OUTPUT, result)
    print("sealed", sha(OUTPUT), result["native_status"], result["native_cost"], wins, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("companion", "seal-gpu3", "combine"))
    args = parser.parse_args()
    original_plan = pilot.freeze()
    if args.stage == "companion":
        run_companion(original_plan)
    elif args.stage == "seal-gpu3":
        print(seal_first_shard(original_plan), flush=True)
    else:
        combine(original_plan)
