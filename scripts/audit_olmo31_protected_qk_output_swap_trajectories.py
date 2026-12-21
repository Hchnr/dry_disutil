"""Describe where the new same-budget model recovers or loses existing task outputs."""

import argparse
import ast
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from drydistill.generation import CODE_END
from scripts import eval_olmo31_protected_qk_output_swap_formal as formal
from scripts.ifeval_run import sha, verify, write_json

REPORT = formal.REPORT
LOCK = REPORT / "trajectory_diagnostic_protocol.json"
OUTPUT = REPORT / "trajectory_diagnostic.json"
METHODS = ("swap", "same_budget", "full_fused")
MISSING = object()
read = formal.read


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for path, digest in p["sources"].items():
            verify(Path(path), digest)
        return p
    if OUTPUT.exists():
        raise ValueError("Diagnostics must follow a frozen analysis protocol")
    formal.freeze()
    paths = (Path(__file__), formal.LOCK, Path("src/drydistill/generation.py"))
    p = {
        "sources": {str(x): sha(x) for x in paths},
        "scope": "Descriptive actual recordings only; no fit or mask changes. "
        "Compare swap and original equal-size model against the same full fused source. Record recovery and damage "
        "relative to both prior entities, first different emitted token or finish, raw and true-EOS math, execution. "
        "Code uses exact source consumed by original scorer; AST equivalence is descriptive. First difference cannot "
        "identify a causal error in a generated branch. Compare code verdict only as recorded after native generation.",
        "prefix_lengths": [32, 128, 256],
    }
    write_json(LOCK, p)
    print("frozen descriptive trajectory protocol", sha(LOCK), flush=True)
    return p


def difference(a, b):
    ga, gb = a["generated"], b["generated"]
    first = next((i for i, (x, y) in enumerate(zip_longest(ga, gb, fillvalue=MISSING)) if x != y), None)
    if first is None:
        return first, "identical" if a["finish"] == b["finish"] else "same_tokens_different_finish"
    if first < 32:
        return first, "0–31"
    if first < 128:
        return first, "32–127"
    return first, "128–255" if first < 256 else "256+"


def source_tuple(case, row):
    source = case["question"] + CODE_END.split(row["text"], maxsplit=1)[0]
    try:
        normalized = ast.dump(ast.parse(source), include_attributes=False)
    except (SyntaxError, ValueError):
        normalized = None
    return source, normalized


def flags(row):
    correct = bool(row["correct"])
    if row["task"] == "gsm8k":
        return {"gsm_raw": correct, "gsm_true_eos": bool(correct and row["finish"] == "eos")}
    return {"human_exec": correct}


def relation(new, old, full):
    if new == old:
        return "stable_right" if old else "stable_wrong"
    if new:
        return "recovered_full_success" if full else "new_success_even_full_wrong"
    return "lost_success_shared_with_full" if full else "lost_original_only_success"


def audit():
    freeze()
    p = formal.freeze()
    formal_report = REPORT / "scores.json"
    scores = read(formal_report)
    verify(formal.LOCK, scores["protocol_sha256"])
    files = {
        "swap": formal.RAW / "formal" / f"{formal.ROLE}.json",
        "same_budget": Path(p["same_parameter_original"]["path"]),
        "full_fused": Path(p["same_full_fused"]["path"]),
    }
    old_expected = p["same_parameter_original"]["sha256"]
    verify(files["same_budget"], old_expected)
    verify(files["full_fused"], scores["raw_sha256"]["full_fused"])
    verify(files["swap"], scores["raw_sha256"][formal.ROLE])
    _, _, prompts = formal.base.official.prompt_batches(p["settings"], p["expected_ids"])
    expected = {(row["task"], row["id"]): row for row, _, _, _ in prompts}
    payload = {}
    for role, path in files.items():
        output = read(path)["rows"]
        payload[role] = {(r["task"], r["id"]): r for r in output}
        if len(payload[role]) != len(output) or payload[role].keys() != expected.keys():
            raise ValueError(f"Formal corpus difference for {role}")
    summary = {
        key: {
            "relations": Counter(),
            "bit_triplets": Counter(),
            "candidate_old_prefix_buckets": {},
            "candidate_full_prefix_buckets": {},
            "finish_transitions_of_changed_outcome": Counter(),
        }
        for key in ("gsm_raw", "gsm_true_eos", "human_exec")
    }
    cases = []
    code_source = Counter()
    code_verdict = Counter()
    for (task, i), case in expected.items():
        a, b, c = (payload[k][task, i] for k in METHODS)
        first_old, old_group = difference(a, b)
        first_full, full_group = difference(a, c)
        success = list(map(flags, (a, b, c)))
        evidence = {
            "task": task,
            "id": i,
            "first_difference_from_same_budget": first_old,
            "first_difference_from_full": first_full,
            "emitted_counts": [len(z["generated"]) for z in (a, b, c)],
            "finishes": [z["finish"] for z in (a, b, c)],
            "metric_success": {},
        }
        for metric in success[0]:
            new, old, full = (z[metric] for z in success)
            fact = relation(new, old, full)
            view = summary[metric]
            evidence["metric_success"][metric] = [new, old, full]
            view["relations"][fact] += 1
            view["bit_triplets"]["".join("1" if x else "0" for x in (new, old, full))] += 1
            view["candidate_old_prefix_buckets"].setdefault(old_group, Counter())[fact] += 1
            view["candidate_full_prefix_buckets"].setdefault(full_group, Counter())[fact] += 1
            if new != old:
                view["finish_transitions_of_changed_outcome"][f"{b['finish']}→{a['finish']} {fact}"] += 1
        if task == "humaneval":
            sa, na = source_tuple(case, a)
            sb, nb = source_tuple(case, b)
            sc, nc = source_tuple(case, c)
            forms = [
                "exact" if x == sa else "same_ast" if n is not None and n == na else "different_ast_or_syntax"
                for x, n in ((sb, nb), (sc, nc))
            ]
            verdicts = [z["verdict"] for z in (a, b, c)]
            if (forms[0] == "exact" and (a["correct"] != b["correct"])) or (
                forms[1] == "exact" and (a["correct"] != c["correct"])
            ):
                raise ValueError(f"Identical exact scored program received different pass status: {i}")
            evidence.update({"scored_source_vs_old_and_full": forms, "execution_verdicts": verdicts})
            code_source[(forms[0], relation(*evidence["metric_success"]["human_exec"]))] += 1
            code_verdict[(verdicts[1], verdicts[0])] += 1
        cases.append(evidence)
    result = {
        "diagnostic_protocol_sha256": sha(LOCK),
        "formal_scores_sha256": sha(formal_report),
        "raw_sha256": {k: sha(v) for k, v in files.items()},
        "arm_order": METHODS,
        "metrics": summary,
        "code_old_to_new_verdict": {f"{a}→{b}": v for (a, b), v in code_verdict.items()},
        "code_scored_source_and_success_change": {f"{a}: {b}": v for (a, b), v in code_source.items()},
        "rows": cases,
    }
    write_json(OUTPUT, result)
    print(
        "sealed trajectory attribution",
        sha(OUTPUT),
        {k: v["relations"] for k, v in summary.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "audit"))
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else audit)()
