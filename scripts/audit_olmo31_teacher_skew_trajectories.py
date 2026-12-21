"""Reconcile frozen teacher-skew trajectories without loading or evaluating a model."""

import ast
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from scripts import audit_olmo31_late_failure_and_fit_pool as prior
from scripts import eval_olmo31_teacher_skew_independent as trial
from scripts.ifeval_run import sha, verify, write_json

OUT = trial.REPORT / "trajectory_audit" / "rows.json"
ROLES = trial.MODELS
PRIMARY = "teacher_skew"
CONTROLS = ("fixed_masked", "reverse_skew")
READ = trial.READ

# These witnesses were manually checked against the author's quantities. The
# parser's original verdict stays intact even when the underlying value is right.
CAP = {
    "fixed_masked": {
        3214: "240 + 1600 is 1840.", 3893: "20.50 + 0.50 is 21.",
        5063: "300 divided by 100 is 3.", 5945: "360 divided by 60 is 6 hours.",
        1112: "42 - 21 -14 = 7", 2212: "So total is 35,200.",
        1164: "33 + 3 = 36.",
    },
    PRIMARY: {
        3893: "20.50 + 0.50 is 21.", 6939: "224 *0.5=112 hours.",
        5063: "300 / 100 = 3 packs.", 3296: "50*40 = $2000.",
        1112: "42 - 21 -14 = 7", 265: "plus 5 feet (Barry's reach) = 9 feet.",
        1164: "33 + 3 = 36.",
    },
    "reverse_skew": {4098: r"\frac{1}{4} = 40\)", 4312: "12 divided by 2 is 6."},
    "math31": {3344: "the answer should be 26.", 4660: "40 / 0.05 = 800."},
}
EOS_FORMAT = {
    "fixed_masked": {304: "The final answer is 36%."},
    PRIMARY: {304: "The final answer is 36%."},
    "reverse_skew": {1249: "The final answer is 135 minutes.", 5945: "hours. Answer: 6", 142: "The final answer is 30%.",
                     304: "The final answer is 36%."},
}
AUTHOR_INCONSISTENT = {
    "fixed_masked": {5214: "Derek now has 120 dogs."},
    PRIMARY: {5214: "120 = 90 - x"},
}
COMPLETED = {
    3344: "6.50 * 4 = 26",
    4660: "40 * 20, which is 800.",
}
CODE_CASES = {397: "Median case adds the missing order branches, exactly matching Math3.1's emitted tokens.",
              335: "All five function bodies have the same arithmetic. Candidate and fixed add three top-level input calls, and the archive records an exception."}


def fingerprint(value):
    return sha256(value.encode()).hexdigest()


def pairs(a, b):
    return {"matched_pass": sum(x and y for x, y in zip(a, b, strict=True)),
            "matched_fail": sum(not x and not y for x, y in zip(a, b, strict=True)),
            "gains": sum(x and not y for x, y in zip(a, b, strict=True)),
            "losses": sum(y and not x for x, y in zip(a, b, strict=True))}


def first_divergence(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) if a != b else None


def verify_archive(domain, directory, location, summary):
    protocol, registry = directory / "protocol.json", directory / "checkpoints.json"
    p, reg = READ(protocol), READ(registry)
    verify(protocol, reg["protocol_sha256"])
    verify(registry, summary[f"{domain}_registry_sha256"])
    cases = {q["id"]: q for q in p["cases"]}
    raw, toks = {}, {}
    for role in ROLES:
        f = location / f"{role}.json"
        verify(f, summary[f"native_{domain}_sha256"][role])
        data = READ(f)
        verify(protocol, data["protocol_sha256"])
        verify(registry, data["model_registry_sha256" if domain == "math" else "registry_sha256"])
        spec = reg["models"][role]
        if data["model"] != spec or data["role"] != role or Counter(q["id"] for q in data["rows"]) != Counter(cases.keys()):
            raise ValueError(f"Wrong coverage or checkpoint: {domain}/{role}")
        tokenizer = Path(spec["path"]) / "tokenizer.json"
        verify(tokenizer, spec["tokenizer_sha256"])
        tok = toks[role] = Tokenizer.from_file(str(tokenizer))
        outputs = raw[role] = {}
        for q in data["rows"]:
            c = cases[q["id"]]
            ids, finish = q["tokens"], q["finish"]
            if (tok.encode(c["prompt"], add_special_tokens=False).ids != c["input_ids"]
                    or (finish == "length") != (len(ids) == p["cap"]) or finish not in ("length", "eos")
                    or set(ids).intersection(p["stops"])):
                raise ValueError(f"Native audit inconsistency: {domain}/{role}/{q['id']}")
            text = tok.decode(ids, skip_special_tokens=False)
            if domain == "math":
                scored = trial.math.rate.score(c, tok, ids, finish)
                if q != (scored | {"original_score": trial.math.archived_score(c, text)}):
                    raise ValueError(f"Stored math scorer did not reproduce: {role}/{q['id']}")
            else:
                text = c["prompt"] + trial.code.code.CODE_SUFFIX.split(text, maxsplit=1)[0]
            outputs[q["id"]] = q | {"audit_text": text}
    return cases, raw, toks


def math_details(n, role, q, tok):
    kind, marker = None, None
    for label, mapping in (("author_value_before_cap", CAP), ("correct_value_format_rejection", EOS_FORMAT),
                           ("author_reference_inconsistent_with_story", AUTHOR_INCONSISTENT)):
        if n in mapping.get(role, {}):
            expected_finish = "eos" if label == "correct_value_format_rejection" else "length"
            if q["strict"] or q["finish"] != expected_finish:
                raise ValueError(f"Archived finish changed on a manually checked witness: {role}/{n}")
            kind, marker = label, mapping[role][n]
    if n in COMPLETED and role == PRIMARY:
        kind, marker = "new_completed_value_versus_fixed", COMPLETED[n]
    witness = prior.first_witness(tok, q["tokens"], marker) if marker else None
    return {
        "answer": q["answer"], "exact": q["exact"], "first_raw_gold_event": q["gold_events"][0] if q["gold_events"] else None,
        "raw_gold_event_count": len(q["gold_events"]), "manual_type": kind, "manual_witness": witness,
    }


def semantic_code(group):
    sources = {role: q["audit_text"] for role, q in group.items()}
    trees = {role: ast.parse(s) for role, s in sources.items()}
    functions = {role: [ast.dump(x, include_attributes=False) for x in tree.body if isinstance(x, ast.FunctionDef)]
                 for role, tree in trees.items()}
    top_input = {role: sum(isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "input"
                           for x in tree.body if not isinstance(x, ast.FunctionDef) for call in ast.walk(x))
                 for role, tree in trees.items()}
    return {"same_function_ast_as_candidate": {role: v == functions[PRIMARY] for role, v in functions.items()},
            "top_level_input_calls": top_input, "effective_completion_suffix": {role: src[-420:] for role, src in sources.items()}}


def summarize(domain, directory, location, summary):
    cases, raw, toks = verify_archive(domain, directory, location, summary)
    rows = []
    for key in cases:
        group = {r: raw[r][key] for r in ROLES}
        lead = group[PRIMARY]
        by_role = {}
        for role, q in group.items():
            ids = q["tokens"]
            diff = first_divergence(lead["tokens"], ids)
            facts = {"finish": q["finish"], "length": len(ids), "first_id": ids[0] if ids else None,
                     "first_id_matches_candidate": ids[:1] == lead["tokens"][:1],
                     "first_unequal_token_zero_based": diff,
                     "identical_tokens_and_finish_to_candidate": diff is None and q["finish"] == lead["finish"]}
            if domain == "math":
                facts.update({"passes": q["strict"]} | math_details(cases[key]["author_row_index"], role, q, toks[role]))
            else:
                facts.update({"passes": q["verdict"] == "pass", "verdict": q["verdict"],
                              "effective_program_sha256": fingerprint(q["audit_text"])})
            by_role[role] = facts
        row = {"id": key, "by_role": by_role}
        if domain == "math":
            row["gold"] = cases[key]["gold"]
        else:
            c = cases[key]
            row["author_split"] = c["source"]["split"]
            if c["source"]["source_id"] in CODE_CASES:
                row["manual"] = CODE_CASES[c["source"]["source_id"]]
                row["code_ast"] = semantic_code(group)
        if len({by_role[r]["passes"] for r in (PRIMARY, *CONTROLS)}) > 1:
            for role in ROLES:
                by_role[role]["terminal_excerpt"] = group[role]["audit_text"][-250:]
        rows.append(row)
    counts = {}
    candidate = [row["by_role"][PRIMARY] for row in rows]
    for role in ROLES:
        arm = [row["by_role"][role] for row in rows]
        passed = sum(q["passes"] for q in arm)
        measure = "strict" if domain == "math" else "executed"
        if passed != summary["summaries"][role][measure]:
            raise ValueError(f"Independent summary disagrees: {domain}/{role}")
        changed = [q["first_unequal_token_zero_based"] for q in arm if q["first_unequal_token_zero_based"] is not None]
        counts[role] = {"pass": passed, "finishes": dict(Counter(q["finish"] for q in arm)),
                        "manual_types": dict(Counter(q["manual_type"] for q in arm if q.get("manual_type"))),
                        "first_id_matches_candidate": sum(q["first_id_matches_candidate"] for q in arm),
                        "identical_tokens_and_finish_to_candidate": sum(q["identical_tokens_and_finish_to_candidate"] for q in arm),
                        "divergent_trace_median_first_difference": median(changed) if changed else None,
                        "paired_candidate_comparison": pairs([q["passes"] for q in candidate], [q["passes"] for q in arm])}
    return {"role_counts": counts, "rows": rows}


def main():
    trial.checked()
    score = READ(trial.OUT)
    verify(trial.LOCK, score["protocol_sha256"])
    previous = prior.ROOT
    refs = [trial.LOCK, trial.OUT, trial.REPORT / "fixed_masked_native_recovery.json", Path(__file__),
            previous / "late_failure_attribution/blind_audit.json",
            previous / "late_failure_fit_pool/terminal_action/probes.json"]
    document = {"scope": "Post-hoc evaluation only. External to construction and future weight selection.",
                "sources": {str(f): sha(f) for f in refs},
                "native_math_sha256": score["native_math_sha256"], "native_code_sha256": score["native_code_sha256"],
                "math": summarize("math", trial.MATH_DIR, trial.MATH_RAW, score),
                "code": summarize("code", trial.CODE_DIR, trial.CODE_RAW, score)}
    if OUT.exists() and READ(OUT) != document:
        raise ValueError(f"The frozen attribution no longer reproduces: {OUT}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not OUT.exists():
        write_json(OUT, document)
    print(OUT, sha(OUT))


if __name__ == "__main__":
    main()
