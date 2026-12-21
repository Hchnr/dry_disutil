"""Attribute fixed-fusion blind failures and freeze a separate historical fitting pool."""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from scripts import audit_olmo31_rational_branch_scout as rational
from scripts import audit_olmo31_two_row_apps_execution as execution
from scripts import eval_olmo31_fusion_branch_transport_extension as extension
from scripts import eval_olmo31_gsm_train_blind128 as blind
from scripts import eval_olmo31_two_row_apps_gate as apps
from scripts.ifeval_run import sha, verify, write_json

ROOT = blind.REPORT.parent
ROLES = ("fixed_masked", "code31", "math31")
read = blind.read

# Manual attribution checks on archived generated tokens. Every text witness is
# tied to the author's actual quantity and is verified against a decoded prefix.
CAP_WITNESSES = {
    1912: ("total boxes 240", "50 pounds per pair, 40 pairs in each of 3 trucks"),
    3096: ("adding 6 degrees gives 56 degrees", "8 / 2 intervals, 50 + 4 × 1.5"),
    6693: (r"\boxed{324}", "54 two-month intervals, 6 dollars per haircut"),
    7120: ("$2320 + $80 = $2400", "2,000 principal + 2.5 years of 160 simple interest"),
    3675: ("$5 + $10 = $15", "5% of 100 for week one, twice that fee for week two"),
    5435: ("200 grams/day * 7 days = 1400 grams", "200 grams a day for 7 days"),
    1104: ("900 - 880 = 20", "900 tickets minus 880 attendees"),
    5660: ("2.75 + 1.25 = 4.0", "2.75 hours plus 1.25 hours"),
    4613: ("30 * 16 = $480", "30 students at 16 dollars each"),
    5880: ("32 + 16 = 48 packs", "author treats packs as units, package size is unspecified"),
    6510: ("12/4 = 3 hours", "12 hours to make 4 videos"),
    4669: ("$24.50 + $7.50 equals $32.00", "19 × 1 + 11 × 0.50 + 30 × 0.25"),
}
PERCENT = {6407: "64%.", 4991: "25%.", 3074: r"\boxed{25\%}", 3026: "64%."}

# These IDs and witnesses come solely from the paired older fitting archives.
# The optional late action experiment starts after an already valid calculation.
FIT_MATH = {
    "math-train-algebra-1537": ("which is -1.", "The conjugate product is 1−2=−1; its reciprocal is −1."),
    "math-train-number_theory-0080": ("Therefore, the answer is 36.", "n=36 meets both LCMs; their prime exponents uniquely determine n."),
    "math-train-number_theory-0840": ("minimal $b$ in this case is $8$.", "a=4 and b=8 attain the minimum; 4 is the smallest integer with 3 divisors."),
    "math-train-number_theory-0358": ("the difference is 9/1100.", "9/11−81/100 exactly equals 9/1100."),
    "math-train-number_theory-0806": ("So the valid pairs are (21, 95) and (35, 57).", "These are the only two unordered two-digit factor pairs of 1995."),
    "math-train-number_theory-0749": ("So, the sum in decimal is 318.", "The two binary integers are 255 and 63."),
}
FIT_CODE = ("apps-train-02873", "apps-train-03684")


def tokenizer(path):
    return Tokenizer.from_file(str(path))


def first_witness(tok, tokens, marker):
    full = tok.decode(tokens, skip_special_tokens=False)
    start = full.index(marker)
    goal = full[: start + len(marker)]
    # Use actual model IDs rather than re-encoding text. The last source token
    # can include extra characters beyond the end of the witnessed sentence.
    for i in range(1, len(tokens) + 1):
        prefix = tok.decode(tokens[:i], skip_special_tokens=False)
        if prefix.startswith(goal):
            return {"tokens_through_witness": i, "marker": marker, "suffix_tokens_after_witness": len(tokens) - i}
    raise ValueError(f"Witness does not survive incremental decoding: {marker}")


def audit_math():
    plan, registry = blind.registry()
    archived = read(blind.OUT)
    verify(blind.LOCK, archived["protocol_sha256"])
    verify(blind.MODELS, archived["model_registry_sha256"])
    results, tokenizers, files = {}, {}, [blind.LOCK, blind.MODELS, blind.OUT]
    cases = {c["id"]: c for c in plan["cases"]}
    for role in ROLES:
        path = blind.WORK / f"{role}.json"
        verify(path, archived["raw_sha256"][role])
        raw, spec = read(path), registry["models"][role]
        verify(blind.LOCK, raw["protocol_sha256"])
        verify(blind.MODELS, raw["model_registry_sha256"])
        if raw["model"] != spec or Counter(r["id"] for r in raw["rows"]) != Counter(cases.keys()):
            raise ValueError(f"Changed model or case coverage: {role}")
        tok = tokenizer(Path(spec["path"]) / "tokenizer.json")
        files.append(path)
        tokenizers[role], results[role] = tok, {}
        for r in raw["rows"]:
            case = cases[r["id"]]
            measured = blind.rate.score(case, tok, r["tokens"], r["finish"])
            if any(r[k] != v for k, v in measured.items()):
                raise ValueError(f"Original math decoding/parser did not reproduce: {role} {r['id']}")
            results[role][r["id"]] = measured
    rows = []
    for case in plan["cases"]:
        key, author_index = case["id"], case["author_row_index"]
        group = {r: results[r][key] for r in ROLES}
        fixed = group["fixed_masked"]
        witness = None
        if fixed["strict"]:
            category = "strict_pass"
        elif author_index in CAP_WITNESSES and fixed["finish"] == "length":
            marker, explanation = CAP_WITNESSES[author_index]
            witness = first_witness(tokenizers["fixed_masked"], fixed["tokens"], marker)
            witness["check"] = explanation
            witness["unit_ambiguity"] = author_index == 5880
            category = "cap_correct_calculation"
        elif fixed["finish"] == "length":
            category = "cap_no_verified_correct_calculation"
        elif author_index in PERCENT and fixed["finish"] == "eos":
            suffix = PERCENT[author_index]
            if not fixed["text"].rstrip().endswith(suffix) or case["gold"] not in suffix or "percent" not in case["question"].lower():
                raise ValueError(f"Invalid percentage witness: {key}")
            witness = {"marker": suffix, "check": "Question requests a percentage; authored gold is its numeric value."}
            category = "eos_correct_percentage_rejected"
        elif fixed["finish"] == "eos" and fixed["answer"] is not None and not fixed["exact"]:
            category = "eos_wrong_numeric"
        else:
            raise ValueError(f"Unclassified blind response: {key}")
        rows.append({"id": key, "gold": case["gold"], "category": category, "witness": witness,
                     "by_role": {r: {"strict": s["strict"], "answer": s["answer"], "finish": s["finish"],
                                     "generated_tokens": len(s["tokens"])} for r, s in group.items()}})
    return {"sources": {str(f): sha(f) for f in files}, "rows": rows}


def topology(program):
    try:
        return ast.dump(ast.parse(program), include_attributes=False)
    except SyntaxError:
        return None


def audit_apps():
    plan, registry = read(apps.LOCK), read(apps.REGISTRY)
    programs, by_role, provenance = execution.effective_programs(plan, registry)
    stable, trial = read(execution.OUT), read(execution.ROUND_RECEIPT)
    verify(execution.LOCK, stable["protocol_sha256"])
    verify(execution.LOCK, trial["protocol_sha256"])
    verify(apps.RESULT, stable["original_scores_sha256"])
    verify(execution.ROUND_RECEIPT, stable["round_by_round_raw_sha256"])
    lock = read(execution.LOCK)
    if lock["original_raw_sha256"] != provenance["artifact_sha256"] or stable["original_raw_sha256"] != provenance["artifact_sha256"]:
        raise ValueError("APPS raw provenance differs from the three execution rounds")
    source_rounds = {tuple(k): [] for k in lock["orders"][0]}
    for order, grades in zip(lock["orders"], trial["rounds"], strict=True):
        for key, grade in zip(order, grades, strict=True):
            source_rounds[tuple(key)].append(grade)
    recorded_rounds = {(r["id"], r["effective_program_sha256"]): r["rounds"] for r in stable["rows"]}
    if source_rounds != recorded_rounds or len(trial["rounds"]) != 3 or any(len(set(r)) != 1 for r in source_rounds.values()):
        raise ValueError("Missing or unstable independent source-program verdicts")
    rows = []
    for c in plan["cases"]:
        key = c["id"]
        archived = {r: by_role[r][key] for r in ROLES}
        fixed_key = archived["fixed_masked"][0]
        fixed_src = programs[fixed_key][0]
        known = {"official_verified_reference": topology(c["reference"])}
        known.update({r: topology(programs[by_role[r][key][0]][0]) for r in apps.ROLES
                      if all(s == "pass" for s in source_rounds[by_role[r][key][0]])})
        matched = []
        if source_rounds[fixed_key][0] != "pass":
            valid = {shape: r for r, shape in known.items() if shape is not None}
            # A passing source found at a whole-line prefix is direct archived
            # execution evidence; parsing or number occurrence alone is not.
            pieces = fixed_src.splitlines(keepends=True)
            matched = sorted({valid[shape] for i in range(len(pieces) + 1)
                              if (shape := topology("".join(pieces[:i]))) in valid})
        rows.append({"id": key, "verified_passing_prefix_matches": matched,
                     "by_role": {r: {"stable_execution": source_rounds[k][0], "finish": q["finish"],
                                     "generated_tokens": len(q["tokens"]), "effective_program_sha256": k[1]}
                                 for r, (k, q) in archived.items()}})
    files = [apps.LOCK, apps.REGISTRY, apps.RESULT, execution.LOCK, execution.OUT, execution.ROUND_RECEIPT]
    return {"sources": {str(f): sha(f) for f in files}, "raw_sha256": provenance["artifact_sha256"], "rows": rows}


def leakage_checks(rows, exclusions):
    math_diagnostic = blind.rate.diag
    all_blocked = [q for cohort in exclusions.values() for q in cohort]
    blocked_ids = {q["id"] for q in all_blocked}
    blocked_words = [math_diagnostic.words(q["question"]) for q in all_blocked]
    blocked_words = {w for w in blocked_words if w}
    blocked_shapes = {blind.template(w) for w in blocked_words}
    blocked_grams = set().union(*(math_diagnostic.grams(w) for w in blocked_words))
    author = apps.selection.original
    blocked_aliases = {a for q in all_blocked for a in author.aliases(q["question"]) if a}
    blocked_apps_urls = {apps.selection.url_key(q["source"]["problem_url"]) for q in exclusions["apps80"]}
    blocked_apps_ids = {q["source"]["source_id"] for q in exclusions["apps80"]}
    blocked_prompts = {q["prompt"] for q in all_blocked if q.get("prompt")}
    for row in rows:
        q = row["case"]
        w = math_diagnostic.words(q["question"])
        if q["id"] in blocked_ids or q["prompt"] in blocked_prompts or w in blocked_words or blind.template(w) in blocked_shapes:
            raise ValueError(f"Case exactly duplicates an excluded task, text, prompt or number template: {q['id']}")
        if row["domain"] == "math" and math_diagnostic.grams(w) & blocked_grams:
            raise ValueError(f"Math problem shares an 8-word sequence with an exclusion: {q['id']}")
        if row["domain"] == "code" and (
            set(author.aliases(q["question"])) & blocked_aliases
            or q["source"]["source_id"] in blocked_apps_ids
            or apps.selection.url_key(q["source"]["problem_url"]) in blocked_apps_urls
        ):
            raise ValueError(f"APPS code prompt alias, author ID or URL overlaps exclusions: {q['id']}")


def freeze_pool():
    # Deliberately read blind *registrations* only. This path has no dependency
    # on audit_math, audit_apps, competition scores, or blind model outputs.
    formal = {name: Path(f"data/diagnostics/{name}.jsonl") for name in ("gsm8k", "humaneval", "math500_prm800k_7ecc794")}
    exclusions = {"gsm128": read(blind.LOCK)["cases"], "apps80": read(apps.LOCK)["cases"]}
    for name, path in formal.items():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        exclusions[name] = [{"id": r.get("id", f"{name}-{i}"), "question": r.get("question", r.get("problem"))}
                            for i, r in enumerate(rows)]
    math_plan = rational.checked()
    math_raw = rational.baselines(math_plan)
    math_tok = tokenizer(Path(math_plan["models"]["fixed_masked"]["path"]) / "tokenizer.json")
    pool = []
    for c in math_plan["cases"]:
        if c["id"] not in FIT_MATH:
            continue
        pair = {r: math_raw[r][c["id"]] for r in rational.ROLES}
        fixed = pair["fixed_masked"]
        marker, check = FIT_MATH[c["id"]]
        evidence = first_witness(math_tok, fixed["tokens"], marker)
        if fixed["finish"] != "length" or math_tok.encode(c["prompt"], add_special_tokens=False).ids != c["input_ids"]:
            raise ValueError(f"Archived correct-calculation/cap witness changed for {c['id']}")
        if evidence["suffix_tokens_after_witness"] < 32:
            raise ValueError(f"No meaningful repeated/reconsidered suffix for {c['id']}")
        pool.append({"domain": "math", "case": c, "archived": pair, "witness": {**evidence, "check": check}})
    code_plan = read(extension.LOCK)
    verify(extension.DATA, extension.DATA_SHA)
    code_tok = tokenizer(code_plan["tokenizer"])
    code_raw = {r: {q["id"]: q for q in extension.results(code_plan, r)["rows"]} for r in extension.ROLES}
    for c, ids, cap in extension.entries(code_plan, code_tok):
        if c["id"] not in FIT_CODE:
            continue
        pair = {r: code_raw[r][c["id"]] for r in extension.ROLES}
        left, right = (pair[r] for r in extension.ROLES)
        first = next(i for i, (a, b) in enumerate(zip(left["tokens"], right["tokens"])) if a != b)
        if left["verdict"] != "pass" or right["verdict"] == "pass" or first < 32:
            raise ValueError(f"Code late disagreement no longer satisfies both gates: {c['id']}")
        pool.append({"domain": "code", "case": {**c, "input_ids": ids, "cap": cap}, "archived": pair,
                     "witness": {"first_unequal_token_zero_based": first}})
    if Counter(q["domain"] for q in pool) != {"math": len(FIT_MATH), "code": len(FIT_CODE)}:
        raise ValueError("Could not verify every predeclared historical pool ID")
    leakage_checks(pool, exclusions)
    assets = [Path(__file__), rational.LOCK, Path(rational.__file__), extension.LOCK, extension.DATA, Path(extension.__file__),
              Path(apps.selection.__file__), blind.LOCK, apps.LOCK, *formal.values(),
              *[rational.WORK / f"{r}.json" for r in rational.ROLES], *[extension.log_path(r) for r in extension.ROLES]]
    return {"scope": "Historical fitting and causal diagnosis only; no blind outputs were opened in this path.",
            "sources": {str(f): sha(f) for f in assets}, "exclusion_counts": {k: len(v) for k, v in exclusions.items()},
            "math_native": {k: math_plan[k] for k in ("batch", "context", "cap", "stops", "models", "reserved_aliases")},
            "code_native": {k: code_plan[k] for k in ("batch", "context", "new_tokens", "stops", "models", "source_slice_zero_based")},
            "rows": pool}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("audit", "freeze-pool"))
    args = cli.parse_args()
    if args.stage == "audit":
        path = ROOT / "late_failure_attribution" / "blind_audit.json"
        payload = {"scope": "Post-hoc evaluation only. Do not use rows or statistics for candidate construction.",
                   "script_sha256": sha(Path(__file__)), "math": audit_math(), "apps": audit_apps()}
    else:
        path = ROOT / "late_failure_fit_pool" / "protocol.json"
        payload = freeze_pool()
    if path.exists() and read(path) != payload:
        raise ValueError(f"Existing receipt differs from reproduced receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        write_json(path, payload)
    print(path, sha(path))


if __name__ == "__main__":
    main()
